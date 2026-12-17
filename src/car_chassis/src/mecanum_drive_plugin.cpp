// 麦轮全向驱动插件（Gazebo Classic ModelPlugin）
//
// 订阅 /cmd_vel，麦轮逆运动学算出 4 个轮子的角速度（仅用于视觉同步转动），
// 对车身直接施加平面速度（vx/vy/wz，含横向移动）。
//
// 为什么不用轮子驱动：4 个轮子是普通圆柱 STL（绕 Y 轴），圆柱轮滚动只产生沿 X 的力，
// 4 轮差动凑不出净 Y 向力，物理上无法实现横向移动。麦轮横移靠 45° 辊子，仿真里没有，
// 故平面速度由底盘 link 上的速度误差 P 控制出力实现（AddForce/AddTorque 走求解器）。
// 旧版 SetLinearVel 直推会把车硬写进墙里：穿透深度被 ODE 修正冲量弹射上天
// （10-04 实测撞东墙后飞到 z=243m、翻车落墙外），力控下车撞墙会真实停下。
//
// <holonomic>（默认 true）：false 时按两轮差速底盘工作（2026-12-11 为圆形扫地机模型 vacuum.urdf 新增）——
//   忽略 /cmd_vel 的 linear.y，并把车身横向速度控制到 0（相当于轮子不侧滑）；只需左右两个轮子关节
//   （front_left_joint / front_right_joint），轮距用 wheel_separation_y，轮子转速按差速运动学算（仅视觉）。
//
// /odom 由本插件发布（odom -> base_footprint），位姿/速度均取物理引擎真值（相对出生点）。
// 不再积分命令速度：力控模式下实际车速≠命令（P 控制有跟踪误差——10-04 实测旋转只到
// 命令的 1/2~2/3；撞墙还会被接触约束顶停），命令积分每转一次就和真值分叉一次（实测
// yaw 累计偏差 110°），grid_builder 拿错误航向投图 → rviz 里地图整体大幅旋转。
// 是否发同款 TF 由 <publish_tf> 参数决定（默认 false）：
//   FAST-LIO 栈（nav2/slam/路线C）保持 false，TF 仍由 FAST-LIO 发，避免双 TF 打架；
//   exploration 栈传 true——FAST-LIO 在仿真点云上会平滑漂移（10-02 实测分叉 7m），
//   2D 建图/Nav2 的定位源换成本插件真值里程计，根治地图重影/障碍消失。

#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/common/Time.hh>
#include <gazebo/physics/Joint.hh>
#include <gazebo/physics/Link.hh>
#include <gazebo/physics/Model.hh>
#include <gazebo/physics/World.hh>
#include <gazebo_ros/node.hpp>
#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <tf2_ros/transform_broadcaster.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <string>

namespace gazebo
{

class MecanumDrivePlugin : public ModelPlugin
{
public:
  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override
  {
    model_ = model;
    // 出生位姿：odom 帧原点 = 出生点（真值里程计按出生点相对量化，换出生点也自洽）
    const auto init_pose = model_->WorldPose();
    init_x_ = init_pose.Pos().X();
    init_y_ = init_pose.Pos().Y();
    init_yaw_ = init_pose.Rot().Yaw();
    ros_node_ = gazebo_ros::Node::Get(sdf);

    // 四轮关节：FL, FR, RL, RR（车头 = +x，对应 joint2/joint1/joint4/joint3）
    const std::string joint_names[4] = {
      sdf->Get<std::string>("front_left_joint", "joint2").first,
      sdf->Get<std::string>("front_right_joint", "joint1").first,
      sdf->Get<std::string>("rear_left_joint", "joint4").first,
      sdf->Get<std::string>("rear_right_joint", "joint3").first,
    };
    holonomic_ = sdf->Get<bool>("holonomic", true).first;
    for (int i = 0; i < 4; ++i) {
      if (!holonomic_ && i >= 2) {
        continue;   // 差速底盘只有左右两个驱动轮
      }
      joints_[i] = model_->GetJoint(joint_names[i]);
      if (!joints_[i]) {
        RCLCPP_ERROR(ros_node_->get_logger(), "找不到关节: %s", joint_names[i].c_str());
      }
    }

    wheel_radius_ = sdf->Get<double>("wheel_radius", 0.0635).first;
    const double sep_x = sdf->Get<double>("wheel_separation_x", 0.48).first;    // 轴距
    const double sep_y = sdf->Get<double>("wheel_separation_y", 0.3326).first;  // 轮距
    lx_ = sep_x / 2.0;
    ly_ = sep_y / 2.0;

    const std::string command_topic = sdf->Get<std::string>("command_topic", "cmd_vel").first;
    const std::string odometry_topic = sdf->Get<std::string>("odometry_topic", "odom").first;
    odometry_frame_ = sdf->Get<std::string>("odometry_frame", "odom").first;
    robot_base_frame_ = sdf->Get<std::string>("robot_base_frame", "base_footprint").first;

    cmd_vel_sub_ = ros_node_->create_subscription<geometry_msgs::msg::Twist>(
        command_topic, 10,
        [this](const geometry_msgs::msg::Twist::SharedPtr msg) { cmd_ = *msg; });

    odom_pub_ = ros_node_->create_publisher<nav_msgs::msg::Odometry>(odometry_topic, 10);

    // <publish_tf>（默认 false）：true 时同步广播 odom->base_footprint TF（见文件头注释）
    publish_tf_ = sdf->Get<bool>("publish_tf", false).first;
    if (publish_tf_) {
      tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(ros_node_);
    }

    // 力控底盘 link + 整车质量/Z 轴惯量（P 控制出力用，见 OnUpdate 1b）
    chassis_ = model_->GetLink("base_link");
    if (!chassis_ && !model_->GetLinks().empty()) {
      chassis_ = model_->GetLinks().front();
    }
    for (const auto & link : model_->GetLinks()) {
      if (link->GetInertial()) {
        mass_ += link->GetInertial()->Mass();
        izz_ += link->GetInertial()->IZZ();
      }
    }

    update_conn_ = event::Events::ConnectWorldUpdateBegin(
        std::bind(&MecanumDrivePlugin::OnUpdate, this));

    RCLCPP_INFO(ros_node_->get_logger(), "%s驱动插件已加载: %s",
                holonomic_ ? "麦轮全向" : "两轮差速", model_->GetName().c_str());
  }

private:
  void OnUpdate()
  {
    const double vx = cmd_.linear.x;
    const double vy = holonomic_ ? cmd_.linear.y : 0.0;   // 差速底盘不能横移
    const double wz = cmd_.angular.z;

    // 1) 车身平面速度：车体系 (vx, vy) 转到世界系
    const double yaw = model_->WorldPose().Rot().Yaw();
    const double vx_w = vx * std::cos(yaw) - vy * std::sin(yaw);
    const double vy_w = vx * std::sin(yaw) + vy * std::cos(yaw);

    // 1a) 姿态守卫：翻车/腾空（穿墙弹射、跌落等）时不施加控制力，
    //     全权交给物理引擎，避免对着异常姿态继续注入能量
    const auto rot = model_->WorldPose().Rot();
    const double base_z = model_->WorldPose().Pos().Z();
    const bool abnormal = base_z > 0.30 ||
      std::abs(rot.Pitch()) > IGN_DTOR(40.0) || std::abs(rot.Roll()) > IGN_DTOR(40.0);

    // 1b) 平面速度用 P 控制出力（AddForce/AddTorque 走求解器）：撞墙时接触
    //     约束抵消推力，车真实停下，不穿透、不会被修正冲量弹上天。
    //     原 SetLinearVel 直推（10-04 实测以 1.44m/s 撞墙穿透后弹到 z=243m、
    //     翻车落在墙外），只保历史注释里的说明。
    if (!abnormal && chassis_) {
      const auto lin = model_->WorldLinearVel();
      const auto ang = model_->WorldAngularVel();
      constexpr double gain = 12.0;   // 1/s，速度误差到加速度的增益
      constexpr double a_max = 8.0;   // m/s^2 力限幅（防求解器被打爆）
      double ax = std::clamp((vx_w - lin.X()) * gain, -a_max, a_max);
      double ay = std::clamp((vy_w - lin.Y()) * gain, -a_max, a_max);
      chassis_->AddForce(ignition::math::Vector3d(ax * mass_, ay * mass_, 0.0));
      double alpha = std::clamp((wz - ang.Z()) * gain, -a_max, a_max);
      // yaw 轴从车体系转到世界系（近似平面，roll/pitch 已被守卫限制在小角度）
      const double tz = alpha * izz_ * std::cos(rot.Roll()) * std::cos(rot.Pitch());
      chassis_->AddTorque(ignition::math::Vector3d(0.0, 0.0, tz));
    }

    // 2) 逆运动学：轮子角速度（仅视觉，摩擦已归零不会反向驱动车身）
    double w[4] = {0.0, 0.0, 0.0, 0.0};
    if (holonomic_) {
      const double S = lx_ + ly_;
      w[0] = (vx - vy - S * wz) / wheel_radius_;  // FL
      w[1] = (vx + vy + S * wz) / wheel_radius_;  // FR
      w[2] = (vx + vy - S * wz) / wheel_radius_;  // RL
      w[3] = (vx - vy + S * wz) / wheel_radius_;  // RR
    } else {
      w[0] = (vx - ly_ * wz) / wheel_radius_;     // 左轮
      w[1] = (vx + ly_ * wz) / wheel_radius_;     // 右轮
    }
    for (int i = 0; i < 4; ++i) {
      if (joints_[i]) {
        joints_[i]->SetVelocity(0, w[i]);
      }
    }

    // 3) 里程计 = 物理引擎真值（相对出生点，参考点 = base_footprint = 四轮几何中心）。
    //    力控下实际车速≠命令（跟踪误差/撞墙顶停），命令积分会持续发散，必须读真值。
    //    yaw 复用第 1 步取的世界系航向（同一物理步内两次读取结果一致）。
    const common::Time now = model_->GetWorld()->SimTime();
    const auto pos = model_->WorldPose().Pos();
    const double dx = pos.X() - init_x_;
    const double dy = pos.Y() - init_y_;
    odom_x_ = std::cos(init_yaw_) * dx + std::sin(init_yaw_) * dy;
    odom_y_ = -std::sin(init_yaw_) * dx + std::cos(init_yaw_) * dy;
    odom_theta_ = yaw - init_yaw_;

    nav_msgs::msg::Odometry odom;
    // 与 Gazebo 雷达点云使用同一物理仿真时刻；ROS /clock 订阅可能晚到一帧。
    odom.header.stamp = rclcpp::Time(now.sec, now.nsec, RCL_ROS_TIME);
    odom.header.frame_id = odometry_frame_;
    odom.child_frame_id = robot_base_frame_;
    odom.pose.pose.position.x = odom_x_;
    odom.pose.pose.position.y = odom_y_;
    odom.pose.pose.position.z = 0.0;
    const double half = odom_theta_ * 0.5;
    odom.pose.pose.orientation.z = std::sin(half);
    odom.pose.pose.orientation.w = std::cos(half);
    // 真值速度：世界系线速度旋回车体系（DWB/EKF 拿到实际车速，撞墙顶停时也如实归零）
    const auto lin = model_->WorldLinearVel();
    odom.twist.twist.linear.x = std::cos(yaw) * lin.X() + std::sin(yaw) * lin.Y();
    odom.twist.twist.linear.y = -std::sin(yaw) * lin.X() + std::cos(yaw) * lin.Y();
    odom.twist.twist.angular.z = model_->WorldAngularVel().Z();

    // 小对角协方差（Nav2/EKF 只用 vx/vy/wz）
    const double cov = 0.001;
    odom.pose.covariance[0] = odom.pose.covariance[7] = odom.pose.covariance[14] = cov;
    odom.twist.covariance[0] = odom.twist.covariance[7] = odom.twist.covariance[14] = cov;

    // 发布节流到 50Hz：OnUpdate 每个物理步都回调（默认 1000Hz），全速率发话题纯浪费；
    // TF 与 odom 同帧同源同时发，下游拿到的一致
    if ((now - last_pub_).Double() >= 0.02) {
      last_pub_ = now;
      odom_pub_->publish(odom);
      if (publish_tf_) {
        geometry_msgs::msg::TransformStamped tf;
        tf.header.stamp = odom.header.stamp;
        tf.header.frame_id = odometry_frame_;
        tf.child_frame_id = robot_base_frame_;
        tf.transform.translation.x = odom_x_;
        tf.transform.translation.y = odom_y_;
        tf.transform.translation.z = 0.0;
        tf.transform.rotation = odom.pose.pose.orientation;
        tf_broadcaster_->sendTransform(tf);
      }
    }
  }

  physics::ModelPtr model_;
  physics::LinkPtr chassis_;
  double mass_ = 0.0;   // 整车总质量
  double izz_ = 0.0;    // 各 link Izz 之和（yaw 力矩用，忽略平行轴项）
  physics::JointPtr joints_[4];
  gazebo_ros::Node::SharedPtr ros_node_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  std::shared_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  event::ConnectionPtr update_conn_;
  bool publish_tf_ = false;
  bool holonomic_ = true;
  common::Time last_pub_;

  geometry_msgs::msg::Twist cmd_;
  double wheel_radius_ = 0.0635;
  double lx_ = 0.24;
  double ly_ = 0.166;
  std::string odometry_frame_ = "odom";
  std::string robot_base_frame_ = "base_footprint";

  double init_x_ = 0.0;
  double init_y_ = 0.0;
  double init_yaw_ = 0.0;   // 出生位姿（odom 帧原点）
  double odom_x_ = 0.0;
  double odom_y_ = 0.0;
  double odom_theta_ = 0.0;
};

GZ_REGISTER_MODEL_PLUGIN(MecanumDrivePlugin)

}  // namespace gazebo
