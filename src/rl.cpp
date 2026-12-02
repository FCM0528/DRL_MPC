#include "rl.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace {
double clip(double x, double lo, double hi) { return std::clamp(x, lo, hi); }

double neutralWeight(const RlConfig& config, std::size_t k) {
    const auto& choices = config.weight_choices[k];
    return choices.empty() ? std::sqrt(config.weight_min[k] * config.weight_max[k])
                           : choices[choices.size() / 2];
}

}

double lateralErrorRate(const VehicleState& state, const ReferencePoint& reference) {
    const double c = std::cos(state.psi), s = std::sin(state.psi);
    const double x_dot = state.vx * c - state.vy * s;
    const double y_dot = state.vx * s + state.vy * c;
    return y_dot - reference.dydx * x_dot;
}

JointRewardTerms jointRewardTerms(double ey, double epsi, double steer, int np,
    const MpcParameters& mpc, const RlConfig& config, double previous_steer,
    int previous_np, const MpcTuningAction& action,
    const MpcTuningAction& previous_action, double vy, double yaw_error,
    double sideslip, double ey_dot, double x) {
    const auto& r = config.reward;
    JointRewardTerms t;
    const double heading = angleDifference(epsi, 0.0);
    const double course = angleDifference(heading + sideslip, 0.0);
    t.lateral = r.w_y * std::pow(clip(ey / r.ey_scale_m, -20.0, 20.0), 2);
    t.heading = r.w_heading * std::pow(clip(heading / r.heading_scale_rad, -20.0, 20.0), 2);
    t.course = r.w_course * std::pow(clip(course / r.heading_scale_rad, -20.0, 20.0), 2);
    const double peak = std::max(0.0, std::abs(ey) - r.peak_threshold_m) / r.peak_threshold_m;
    t.peak = r.w_peak * peak * peak;
    const double growth = std::max(0.0, std::abs(ey + r.lateral_growth_preview_s * ey_dot)
        - std::abs(ey)) / r.ey_scale_m;
    t.growth = r.w_lateral_growth * growth * growth;
    const double steer_rate = (steer - previous_steer) / (r.steer_rate_scale_rad_s * mpc.dt);
    t.steering = r.w_steer * std::pow(clip(steer / mpc.max_steer, -1.0, 1.0), 2) +
        r.w_steer_rate * std::pow(clip(steer_rate, -5.0, 5.0), 2);
    const double slip = std::max(0.0, std::abs(sideslip) / r.sideslip_threshold_rad - 1.0);
    t.safety = r.w_sideslip * slip * slip +
        r.w_yaw_error * std::pow(clip(yaw_error / 0.25, -3.0, 3.0), 2);
    const double span_np = static_cast<double>(config.max_np - config.min_np);
    const double np_change_scale = r.np_change_scale_steps > 0.0 ? r.np_change_scale_steps : span_np;
    const double np_change = previous_np < config.min_np ? 0.0 :
        clip(std::abs(np - previous_np) / np_change_scale, 0.0, 1.0);
    t.parameter_switch = r.w_np_change * np_change * np_change;
    const std::array<double, 3> weights{action.q_y, action.q_psi, action.r_delta};
    const std::array<double, 3> old{previous_action.q_y, previous_action.q_psi,
                                     previous_action.r_delta};
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const std::size_t k = i == 2 ? 5 : i;
        const double center = neutralWeight(config, k);
        const double span = 0.5 * std::log(config.maxWeight(k) / config.minWeight(k));
        const double diff = clip(std::log(weights[i] / old[i]) / span, -2.0, 2.0);
        const double deviation = clip(std::log(weights[i] / center) / span, -1.0, 1.0);
        t.parameter_switch += r.w_weight_change * diff * diff / 3.0;
        t.other += r.w_weight_deviation * deviation * deviation / 3.0;
    }
    t.other += r.w_horizon * clip((np - config.min_np) / span_np, 0.0, 1.0) +
        r.w_vy * std::pow(clip(vy / 2.0, -3.0, 3.0), 2);
    if (r.waveBalance() && !r.phaseBalance() && x >= r.wave_bounds.front() && x <= r.wave_bounds.back()) {
        const std::size_t i = x < r.wave_bounds[1] ? 0 : 1;
        const double weight = (r.wave_bounds.back() - r.wave_bounds.front()) /
            (2 * (r.wave_bounds[i+1] - r.wave_bounds[i]));
        const auto huber = [](double z) { return z <= 1.0 ? z*z : 2*z-1; };
        t.wave_tracking = weight * r.w_wave_tracking * huber(std::abs(ey) / r.wave_rmse_refs[i]);
        t.wave_peak = weight * r.w_wave_peak * huber(std::max(0.0, std::abs(ey) / r.wave_peak_refs[i] - 0.7));
    }
    return t;
}

void PhaseRewardProgress::update(JointRewardTerms& t, const RlConfig& config, double previous_x,
                                double x, double ey, double ay, double beta, int decision) {
    const auto& b = config.reward.wave_bounds;
    const auto& r = config.reward;
    const auto maximum = [](const std::array<double,2>& values) { return std::max(values[0], values[1]); };
    const double old_worst = maximum(absolute_), old_peak = maximum(peak_);
    const double old_peak_sum = peak_[0]+peak_[1];
    double linear = 0., quadratic = 0.;
    double constraint_increment = 0.;
    const auto waveConstraint = [&](std::size_t i) {
        const auto squareExcess = [](double ratio) { return std::pow(std::max(0.,ratio-1.),2); };
        return r.wave_constraint_weights[0]*squareExcess(peak_[i]) +
               r.wave_constraint_weights[1]*squareExcess(absolute_[i]/r.wave_constraint_mae_scale[i]) +
               r.wave_constraint_weights[2]*squareExcess(std::sqrt(squared_[i])/r.wave_constraint_rmse_scale[i]);
    };
    for (std::size_t i = 0; i < 2; ++i) {
        const double before = r.constrainedPhaseBalance() ? waveConstraint(i) : 0.;
        const double span = b[i+1] - b[i];
        const double dx = std::max(0., std::min(x,b[i+1])-std::max(previous_x,b[i]));
        const double a = std::abs(ey)/r.wave_mae_refs[i] * dx/span;
        const double s = std::pow(ey/r.wave_rmse_refs[i],2) * dx/span;
        absolute_[i] += a;
        squared_[i] += s;
        linear += a;
        quadratic += s;
        if (x >= b[i] && (i == 0 ? x < b[i+1] : x <= b[i+1]))
            peak_[i] = std::max(peak_[i], std::abs(ey)/r.wave_peak_refs[i]);
        if (r.constrainedPhaseBalance()) constraint_increment += waveConstraint(i)-before;
    }
    if (x >= b[0] && x <= b[2]) {
        t.lateral = 0.;
        t.peak = 0.;
    }
    const double scale = 20. * config.decision_steps * std::pow(config.discount_gamma, -decision);
    t.wave_tracking = scale * (.25*linear + .075*quadratic + .25*(maximum(absolute_)-old_worst));
    t.wave_peak = scale * (.15*(peak_[0]+peak_[1]-old_peak_sum) + .20*(maximum(peak_)-old_peak));
    t.wave_constraint = scale*constraint_increment;
    const auto nearLimit = [](double value, double limit) {
        return std::pow(std::max(0.,(std::abs(value)/limit-.8)/.2),2);
    };
    t.safety += .25*(nearLimit(ay,.85*9.80665)+nearLimit(beta,.08726646259971647));
}

void PhaseRewardProgress::appendObservation(RoadPreviewObservation& obs, double x, double end, int decision) const {
    for (const auto& stats : {absolute_,squared_,peak_})
        for (double value : stats) obs.push_back(std::asinh(value));
    obs.push_back(clip(x/end,0.,1.));
    obs.push_back(std::asinh(decision/100.));
}

double scalarizedRlReward(double ey, double epsi, double steer, int np,
                          const MpcParameters& mpc, const RlConfig& config,
                          double previous_steer, int previous_np,
                          const MpcTuningAction& action,
                          const MpcTuningAction& previous_action,
                          double vy, double yaw_error, double sideslip, double ey_dot, double x) {
    const auto& r = config.reward;
    if (r.jointTracking()) {
        return -r.reward_scale * jointRewardTerms(ey, epsi, steer, np, mpc,
            config, previous_steer, previous_np, action, previous_action,
            vy, yaw_error, sideslip, ey_dot, x).total();
    }
    const double normalized_ey = ey / r.ey_scale_m;
    if (r.tracking_v2 && mpc.track_course)
        epsi = angleDifference(epsi + sideslip, 0.0);
    const double normalized_epsi = clip(epsi / r.epsi_scale_rad, -20.0, 20.0);
    const double peak_excess = std::max(0.0, std::abs(ey) - r.peak_threshold_m) /
                               r.peak_threshold_m;
    // Smooth absolute tracking error: the paper's normalized |e| term with a
    // finite derivative at zero. L(1)=1; large errors retain a linear signal.
    const auto tracking_loss = [](double error) {
        return (std::sqrt(1.0 + error * error) - 1.0) /
               (std::sqrt(2.0) - 1.0);
    };
    const double normalized_steer = clip(steer / mpc.max_steer, -1.0, 1.0);
    const double steer_rate_scale = r.tracking_v2 ? r.steer_rate_scale_rad_s : mpc.max_steer_rate;
    const double normalized_steer_rate = std::abs(steer - previous_steer) /
        (steer_rate_scale * mpc.dt);
    const double bounded_steer_rate = std::min(normalized_steer_rate, 2.0);
    // The linear tail still distinguishes large spikes without a quadratic outlier.
    const double steer_rate_loss = bounded_steer_rate * bounded_steer_rate +
        (r.tracking_v2 ? 4.0 * (normalized_steer_rate - bounded_steer_rate) : 0.0);
    const double sideslip_excess = r.tracking_v2
        ? std::max(0.0, std::abs(sideslip) / r.sideslip_threshold_rad - 1.0) : 0.0;
    const double horizon_fraction = clip((np - config.min_np) /
        static_cast<double>(config.max_np - config.min_np), 0.0, 1.0);
    const double horizon_change = previous_np < config.min_np ? 0.0 :
        clip(std::abs(np - previous_np) /
             static_cast<double>(config.max_np - config.min_np), 0.0, 1.0);
    const std::array<double, 3> weights{action.q_y, action.q_psi, action.r_delta};
    const std::array<double, 3> old_weights{previous_action.q_y, previous_action.q_psi,
        previous_action.r_delta};
    constexpr std::array<std::size_t, 3> weight_indices{0, 1, 5};
    double deviation = 0.0, change = 0.0;
    // Only the three learned Q/R weights contribute to action regularization.
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto k = weight_indices[i];
        const double center = neutralWeight(config, k);
        const double log_span = 0.5 * std::log(config.maxWeight(k) / config.minWeight(k));
        const double log_weight = clip(std::log(weights[i] / center) / log_span, -1.0, 1.0);
        deviation += log_weight * log_weight / 3.0;
        const double log_change = clip(std::log(weights[i] / old_weights[i]) / log_span, -2.0, 2.0);
        change += log_change * log_change / 3.0;
    }
    const double lateral_loss = r.squared_lateral_reward
        ? normalized_ey * normalized_ey
        : tracking_loss(clip(normalized_ey, -20.0, 20.0));
    // Penalize a predicted increase in absolute error, including crossing the line too fast.
    const double growth = std::max(0.0, std::abs(ey + r.lateral_growth_preview_s * ey_dot)
        - std::abs(ey)) / r.ey_scale_m;
    const std::array<double, 12> terms{{r.w_y * lateral_loss,
        r.w_peak * peak_excess * peak_excess, r.w_psi * tracking_loss(normalized_epsi),
        r.w_lateral_growth * growth * growth,
        r.w_steer * normalized_steer * normalized_steer,
        r.w_steer_rate * steer_rate_loss,
        r.w_sideslip * sideslip_excess * sideslip_excess,
        r.w_horizon * horizon_fraction + r.w_np_change * horizon_change * horizon_change,
        r.w_vy * std::pow(clip(vy / 2.0, -3.0, 3.0), 2),
        r.w_yaw_error * std::pow(clip(yaw_error / 0.25, -3.0, 3.0), 2),
        r.w_weight_change * change, r.w_weight_deviation * deviation}};
    const double loss = std::accumulate(terms.begin(), terms.end(), 0.0);
    if (r.squared_lateral_reward)
        return -r.reward_scale * loss;
    // Zero is the best possible reward. Smaller losses move a negative return
    // toward zero; log1p keeps a useful signal without clipping large errors.
    return -4.0 * r.reward_scale * std::log1p(loss);
}

double rlDecisionReward(double step_reward_sum, int steps, int qp_failures,
                        bool failed, bool incomplete, const RlConfig& config) {
    const auto& r = config.reward;
    const int penalized_qp = config.penalize_qp_failure ? qp_failures : 0;
    if (r.tracking_v2 || r.jointTracking()) {
        const int valid_steps = steps - static_cast<int>(failed);
        const double mean = step_reward_sum / (std::max(1, valid_steps) * r.reward_scale);
        const double terminal = failed ? r.failure_penalty
            : (incomplete ? r.incomplete_episode_penalty : 0.0);
        return mean - penalized_qp * r.qp_failure_penalty - terminal;
    }
    const double penalties = (penalized_qp + static_cast<int>(failed)) * r.failure_penalty +
        (incomplete ? r.incomplete_episode_penalty : 0.0);
    return (step_reward_sum / r.reward_scale - penalties) / std::max(1, steps);
}

MpcTuningAction neutralRlAction(const RlConfig& config) {
    MpcTuningAction action;
    action.np = config.nominal_np;
    action.q_y = neutralWeight(config, 0);
    action.q_psi = neutralWeight(config, 1);
    action.q_vy = neutralWeight(config, 2);
    action.q_r = neutralWeight(config, 3);
    action.r_steer = neutralWeight(config, 4);
    action.r_delta = neutralWeight(config, 5);
    return action;
}

MpcTuningAction advanceRlTuning(const std::array<double, 4>& action,
                               const MpcTuningAction& previous,
                               const RlConfig& config, MpcTuningAction* incremental_request) {
    for (double value : action)
        if (!std::isfinite(value) || value < -1.0 || value > 1.0)
            throw std::invalid_argument("STEP actions must be finite values in [-1,1]");

    auto next = previous;
    const double np_action = action[0];
    int requested_np = previous.np;
    if (config.incrementalNp()) {
        const int steps = static_cast<int>(std::lround(np_action * config.max_np_change_per_decision / config.np_step));
        requested_np += steps * config.np_step;
        next.np = std::clamp(requested_np, config.min_np, config.max_np);
    } else {
        const int extent = np_action >= 0.0 ? config.max_np - config.nominal_np
                                           : config.nominal_np - config.min_np;
        const double continuous_np = config.nominal_np + np_action * extent;
        const int steps = static_cast<int>(std::lround((continuous_np - config.min_np) / config.np_step));
        next.np = config.min_np + steps * config.np_step;
        if (config.max_np_change_per_decision > 0) {
            const int max_change = (config.max_np_change_per_decision / config.np_step) * config.np_step;
            next.np = std::clamp(next.np, previous.np - max_change, previous.np + max_change);
        }
    }

    const double max_step = std::log(config.max_weight_ratio_per_decision);
    const auto weight = [&](std::size_t k, double request, double last) {
        const auto& choices = config.weight_choices[k];
        if (config.weight_action_mode == "legacy" && !choices.empty()) {
            const auto index = std::lround((request + 1.0) * (choices.size() - 1) / 2.0);
            return choices[static_cast<std::size_t>(index)];
        }
        const double center = neutralWeight(config, k);
        const double lo = std::log(config.minWeight(k) / center);
        const double hi = std::log(config.maxWeight(k) / center);
        const double target = std::log(center) + request * (request >= 0.0 ? hi : -lo);
        if (config.weight_action_mode == "continuous_weights")
            return std::exp(clip(target, std::log(last) - max_step, std::log(last) + max_step));
        if (!config.smooth_tuning) return std::exp(target);
        const double current = std::log(last);
        const double error = target - current;
        // Hold the current weight when the request differs by about 0.2% or less.
        if (std::abs(error) <= 0.002) return last;
        return std::exp(current + clip(0.25 * error, -max_step, max_step));
    };
    auto requested = next;
    requested.np = requested_np;
    if (config.incrementalWeights()) {
        const double max_log_delta = std::log(1.08);
        requested.q_y = previous.q_y * std::exp(action[1] * max_log_delta);
        requested.q_psi = previous.q_psi * std::exp(action[2] * max_log_delta);
        requested.r_delta = previous.r_delta * std::exp(action[3] * max_log_delta);
        next.q_y = std::clamp(requested.q_y, config.minWeight(0), config.maxWeight(0));
        next.q_psi = std::clamp(requested.q_psi, config.minWeight(1), config.maxWeight(1));
        next.r_delta = std::clamp(requested.r_delta, config.minWeight(5), config.maxWeight(5));
    } else {
        next.q_y = weight(0, action[1], previous.q_y);
        next.q_psi = weight(1, action[2], previous.q_psi);
        next.r_delta = weight(5, action[3], previous.r_delta);
    }
    if (incremental_request) *incremental_request = requested;
    return next;
}

double roadPreviewDuration(const RlConfig& config, double mpc_dt) {
    const double decision_s = mpc_dt * config.decision_steps;
    const int slew = (config.max_np_change_per_decision / config.np_step) * config.np_step;
    const int span = config.max_np - config.min_np;
    const int ramp_decisions = slew > 0 ? (span + slew - 1) / slew : 0;
    constexpr double margin_s = 0.30;
    return std::max(config.curvature_preview_s, (ramp_decisions + 1) * decision_s + margin_s);
}

double roadPreviewDistance(const RlConfig& config, double mpc_dt, double x_speed) {
    if (x_speed <= 0.0) return 0.0;
    const double distance = std::max(config.road_preview_min_m,
        x_speed * roadPreviewDuration(config, mpc_dt));
    return config.road_preview_max_m > 0.0
        ? std::min(distance, config.road_preview_max_m) : distance;
}

RoadPreviewObservation makeRoadPreviewObservation(
    const VehicleState& state, const DoubleLaneChange& reference,
    const std::function<double(double)>& grip_at_x, double distance_m,
    const MpcParameters& mpc, const RlConfig& config, int current_np, double previous_steer,
    const MpcTuningAction* executed) {
    constexpr double gravity = 9.80665;
    constexpr double demand_threshold = 1.0;
    constexpr int samples = 32;
    const double speed = std::hypot(state.vx, state.vy);
    const double x_speed = std::max(0.0,
        state.vx * std::cos(state.psi) - state.vy * std::sin(state.psi));
    const double requested_preview_m = roadPreviewDistance(config, mpc.dt, x_speed);
    const auto point = reference.at(state.x);
    const double end_x = std::min(distance_m, point.x_max);
    const double preview_m = std::min(requested_preview_m, std::max(0.0, end_x - state.x));
    const double station_step = preview_m / samples;
    const double grip = grip_at_x(state.x);
    const double curvature = reference.controlCurvature(state.x, mpc.reference_curvature_sigma_m);
    const double near_m = std::min(preview_m, 0.6 * x_speed);
    const double demand_scale = speed * speed / gravity;
    double peak_demand = demand_scale * std::abs(curvature) / grip;
    double near_demand = peak_demand;
    double min_grip = grip;
    double demand_arrival_fraction = peak_demand >= demand_threshold ? 0.0 : 1.0;
    double curvature_change = 0.0;
    double curvature_rate = 0.0;
    double previous_curvature = curvature;
    for (int i = 1; i <= samples && station_step > 0.0; ++i) {
        const double x = state.x + i * station_step;
        const double future = reference.controlCurvature(x, mpc.reference_curvature_sigma_m);
        const double future_grip = grip_at_x(x);
        const double demand = demand_scale * std::abs(future) / future_grip;
        min_grip = std::min(min_grip, future_grip);
        if (i * station_step <= near_m)
            near_demand = std::max(near_demand, demand);
        if (peak_demand < demand_threshold && demand >= demand_threshold)
            demand_arrival_fraction = i * station_step / requested_preview_m;
        peak_demand = std::max(peak_demand, demand);
        if (std::abs(future - curvature) > std::abs(curvature_change))
            curvature_change = future - curvature;
        curvature_rate = std::max(curvature_rate, std::abs(future - previous_curvature) / station_step);
        previous_curvature = future;
    }
    const double near_x = state.x + near_m;
    const double heading_change = angleDifference(reference.at(near_x).psi, point.psi);
    const double course_error = angleDifference(state.psi + vehicleSideslip(state), point.psi);
    RoadPreviewObservation obs{clip(speed / 30.0, 0.0, 2.0),
            clip(curvature * 25.0, -1.0, 1.0),
            clip(curvature_change * 25.0, -1.0, 1.0),
            clip(curvature_rate * 100.0, 0.0, 1.0),
            clip(heading_change / 0.30, -1.0, 1.0),
            clip(grip / 1.5, 0.0, 1.0),
            clip(peak_demand / config.grip_demand_clip, 0.0, 1.0),
            clip(demand_arrival_fraction, 0.0, 1.0),
            clip(std::asinh((state.y - point.y) / config.reward.ey_scale_m), -4.0, 4.0),
            clip(std::asinh(course_error / config.reward.epsi_scale_rad), -4.0, 4.0),
            clip(previous_steer / mpc.max_steer, -1.0, 1.0),
            clip(2.0 * (current_np - config.min_np) /
                static_cast<double>(config.max_np - config.min_np) - 1.0, -1.0, 1.0)};
    const bool phase = config.observation_profile == "road_preview_phase_v1";
    if (config.observation_profile == "road_preview_v2" || config.observation_profile == "road_preview_joint" || phase) {
        obs.push_back(clip(min_grip / 1.5, 0.0, 1.0));
        obs.push_back(clip(near_demand / config.grip_demand_clip, 0.0, 1.0));
    }
    if (config.observation_profile == "road_preview_joint" || phase) {
        const auto& current = executed ? *executed : neutralRlAction(config);
        obs.push_back(clip(angleDifference(state.psi, point.psi) / config.reward.heading_scale_rad, -4.0, 4.0));
        obs.push_back(clip(vehicleSideslip(state) / config.reward.sideslip_threshold_rad, -4.0, 4.0));
        obs.push_back(clip((state.r - state.vx * point.curvature) / 0.25, -4.0, 4.0));
        for (const auto pair : {std::pair<double, std::size_t>{current.q_y, 0}, {current.q_psi, 1}, {current.r_delta, 5}}) {
            const double center = neutralWeight(config, pair.second);
            const double span = std::max(std::log(config.maxWeight(pair.second) / center),
                                         std::log(center / config.minWeight(pair.second)));
            obs.push_back(clip(std::log(pair.first / center) / span, -1.0, 1.0));
        }
    }
    if (phase) {
        const auto& b = config.reward.wave_bounds;
        obs.push_back(clip(lateralErrorRate(state,point)/2.,-4.,4.));
        obs.push_back(clip(state.body_ay/9.80665,-1.5,1.5));
        for (std::size_t i=0; i<2; ++i)
            obs.push_back(clip((state.x-b[i])/(b[i+1]-b[i]),0.,1.));
        for (double seconds : {.25,.85})
            obs.push_back(clip(25.*reference.controlCurvature(std::min(end_x,state.x+seconds*x_speed),
                                                             mpc.reference_curvature_sigma_m),-1.,1.));
    }
    return obs;
}

MpcParameters applyRlAction(const MpcParameters& base, const MpcTuningAction& action,
                            const RlConfig& config) {
    const std::array<double, 6> weights{{action.q_y, action.q_psi,
        action.q_vy, action.q_r, action.r_steer, action.r_delta}};
    for (std::size_t k : {0u, 1u, 5u})
        if (!std::isfinite(weights[k]) || weights[k] < config.minWeight(k) - 1e-9 ||
            weights[k] > config.maxWeight(k) + 1e-9)
            throw std::invalid_argument("RL absolute Q/R weight is outside configured bounds");
    MpcParameters result = base;
    result.np = std::clamp(action.np, std::max(config.min_np, base.nc), config.max_np);
    result.q_y = action.q_y;
    result.q_psi = action.q_psi;
    result.r_delta = action.r_delta;
    return result;
}
