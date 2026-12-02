#include "config.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace {
constexpr double pi = 3.14159265358979323846264338327950288;
constexpr double deg2rad = pi / 180.0;
constexpr double kmh_per_mps = 3.6;

std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}
std::string lower(std::string s) {
    for (char& c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
double readDouble(const std::string& value, const std::string& key) {
    std::size_t used = 0;
    double v;
    try { v = std::stod(value, &used); }
    catch (const std::exception&) { throw std::invalid_argument("Invalid number for " + key + ": " + value); }
    if (used != value.size() || !std::isfinite(v))
        throw std::invalid_argument("Invalid finite number for " + key + ": " + value);
    return v;
}
std::vector<double> readWeightChoices(const std::string& value, const std::string& key) {
    std::vector<double> choices;
    std::size_t start = 0;
    for (;;) {
        const auto comma = value.find(',', start);
        choices.push_back(readDouble(trim(value.substr(start, comma - start)), key));
        if (comma == std::string::npos) return choices;
        start = comma + 1;
    }
}
int readInt(const std::string& value, const std::string& key) {
    std::size_t used = 0;
    int v;
    try { v = std::stoi(value, &used); }
    catch (const std::exception&) { throw std::invalid_argument("Invalid integer for " + key + ": " + value); }
    if (used != value.size())
        throw std::invalid_argument("Invalid integer for " + key + ": " + value);
    return v;
}
bool readBool(const std::string& value, const std::string& key) {
    const auto v = lower(value);
    if (v == "true" || v == "yes" || v == "1" || v == "on") return true;
    if (v == "false" || v == "no" || v == "0" || v == "off") return false;
    throw std::invalid_argument("Invalid boolean for " + key + ": " + value);
}
void positive(double n, const char* name) {
    if (!std::isfinite(n) || n <= 0.0)
        throw std::invalid_argument(std::string(name) + " must be positive and finite");
}
void nonnegative(double n, const char* name) {
    if (!std::isfinite(n) || n < 0.0)
        throw std::invalid_argument(std::string(name) + " must be nonnegative and finite");
}
}  // namespace

void overrideConfig(AppConfig& c, const std::string& qualified_key,
                    const std::string& raw_value) {
    const std::string key = lower(trim(qualified_key));
    const std::string value = trim(raw_value);
    if (key == "rl_reward.squared_lateral_reward") {
        c.rl.reward.squared_lateral_reward = readBool(value, key);
        return;
    }
    if (key == "rl.weight_action_mode") { c.rl.weight_action_mode = lower(value); return; }
    if (key == "rl.action_execution_mode") { c.rl.action_execution_mode = lower(value); return; }
    if (key == "rl.policy_action_dims") { c.rl.policy_action_dims = readInt(value, key); return; }
    if (key == "rl.policy_action_names") { c.rl.policy_action_names = lower(value); return; }
    if (key == "rl_reward.mode") { c.rl.reward.mode = lower(value); return; }
    if (key == "rl_reward.w_heading") { c.rl.reward.w_heading = readDouble(value, key); return; }
    if (key == "rl_reward.w_course") { c.rl.reward.w_course = readDouble(value, key); return; }
    if (key == "rl_reward.heading_scale_rad") { c.rl.reward.heading_scale_rad = readDouble(value, key); return; }
    if (key == "rl_reward.wave_start_m") { c.rl.reward.wave_bounds[0] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_split_m") { c.rl.reward.wave_bounds[1] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_end_m") { c.rl.reward.wave_bounds[2] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_rmse_1_m") { c.rl.reward.wave_rmse_refs[0] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_rmse_2_m") { c.rl.reward.wave_rmse_refs[1] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_peak_1_m") { c.rl.reward.wave_peak_refs[0] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_peak_2_m") { c.rl.reward.wave_peak_refs[1] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_mae_1_m") { c.rl.reward.wave_mae_refs[0] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_mae_2_m") { c.rl.reward.wave_mae_refs[1] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_constraint_peak") { c.rl.reward.wave_constraint_weights[0] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_constraint_mae") { c.rl.reward.wave_constraint_weights[1] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_constraint_rmse") { c.rl.reward.wave_constraint_weights[2] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_constraint_mae_scale_1") { c.rl.reward.wave_constraint_mae_scale[0] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_constraint_mae_scale_2") { c.rl.reward.wave_constraint_mae_scale[1] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_constraint_rmse_scale_1") { c.rl.reward.wave_constraint_rmse_scale[0] = readDouble(value, key); return; }
    if (key == "rl_reward.wave_constraint_rmse_scale_2") { c.rl.reward.wave_constraint_rmse_scale[1] = readDouble(value, key); return; }
    if (key == "rl_reward.w_wave_tracking") { c.rl.reward.w_wave_tracking = readDouble(value, key); return; }
    if (key == "rl_reward.w_wave_peak") { c.rl.reward.w_wave_peak = readDouble(value, key); return; }
    // Read archived INIs without restoring retired options.
    static const std::set<std::string> retired_rl_keys{
        "rl.algorithm", "rl.actor_learning_rate", "rl.np_exploration_scale",
        "rl.terminal_scale", "rl.episodes", "rl.seed",
        "rl.curriculum", "rl.focus_target_speeds", "rl.vary_road_transition",
        "rl.preserve_source_road", "rl.relative_advantage", "rl.align_integer_np",
        "rl.direct_block_reward", "rl.strict_tracking_selection", "rl.low_speed_blend",
        "rl.blend_start_kmh", "rl.blend_end_kmh", "rl.high_speed_blend",
        "rl.high_blend_start_kmh", "rl.high_blend_end_kmh", "rl.model_file",
        "rl.warm_start_file", "rl.resume_state_file", "rl.resume_actor_fallback",
        "rl.train_speed_min_kmh", "rl.train_speed_min_mps", "rl.train_speed_max_kmh",
        "rl.train_speed_max_mps",
        "rl.tuning_ay_start_mps2", "rl.tuning_ay_full_mps2",
    };
    if (retired_rl_keys.find(key) != retired_rl_keys.end()) return;
    if (key == "experiment.name") c.experiment = value;
    else if (key == "simulation.distance_m") {
        c.stop_at_reference_end = lower(value) == "reference_end";
        if (!c.stop_at_reference_end) c.distance_m = readDouble(value, key);
    }
    else if (key == "simulation.output") c.output = value;
    else if (key == "simulation.open_report") c.open_report = readBool(value, key);
    else if (key == "simulation.plant") c.plant = lower(value);

    else if (key == "carsim.simfile") c.carsim.simfile = value;
    else if (key == "carsim.solver_dll") c.carsim.solver_dll = value;
    else if (key == "carsim.reference_table_csv") {
        if (!value.empty())
            throw std::invalid_argument("Reference CSV overrides were removed; use the CarSim LTARG_TABLE");
    }
    else if (key == "carsim.sync_browser_result") c.carsim.sync_browser_result = readBool(value, key);
    else if (key == "carsim.steering_left_index") c.carsim.steering_left_index = readInt(value, key);
    else if (key == "carsim.steering_right_index") c.carsim.steering_right_index = readInt(value, key);
    else if (key == "carsim.steering_gain") c.carsim.steering_gain = readDouble(value, key);
    else if (key == "carsim.steering_input") {
        const auto input = lower(value);
        if (input != "road_wheels" && input != "steering_wheel")
            throw std::invalid_argument("carsim.steering_input must be road_wheels or steering_wheel");
        c.carsim.steering_wheel_input = input == "steering_wheel";
    }
    else if (key == "carsim.x_keyword") c.carsim.state_keywords[0] = value;
    else if (key == "carsim.y_keyword") c.carsim.state_keywords[1] = value;
    else if (key == "carsim.yaw_keyword") c.carsim.state_keywords[2] = value;
    else if (key == "carsim.vx_keyword") c.carsim.state_keywords[3] = value;
    else if (key == "carsim.vy_keyword") c.carsim.state_keywords[4] = value;
    else if (key == "carsim.yaw_rate_keyword") c.carsim.state_keywords[5] = value;

    else if (key == "vehicle.mass_kg") c.vehicle.mass = readDouble(value, key);
    else if (key == "vehicle.iz_kgm2") c.vehicle.iz = readDouble(value, key);
    else if (key == "vehicle.a_m") c.vehicle.a = readDouble(value, key);
    else if (key == "vehicle.b_m") c.vehicle.b = readDouble(value, key);
    else if (key == "vehicle.speed_kmh") c.vehicle.vx = readDouble(value, key) / kmh_per_mps;
    else if (key == "tire.data_file") c.tire_data_file = value;
    else if (key == "tire.road_grip_scale") c.vehicle.road_grip_scale = readDouble(value, key);

    else if (key == "mpc.np") c.mpc.np = readInt(value, key);
    else if (key == "horizon_schedule.short_np") c.horizon_schedule.short_np = readInt(value, key);
    else if (key == "horizon_schedule.lookahead_s") c.horizon_schedule.lookahead_s = readDouble(value, key);
    else if (key == "horizon_schedule.enter_ratio") c.horizon_schedule.enter_ratio = readDouble(value, key);
    else if (key == "horizon_schedule.exit_ratio") c.horizon_schedule.exit_ratio = readDouble(value, key);
    else if (key == "mpc.nc") c.mpc.nc = readInt(value, key);
    else if (key == "mpc.dt_s") c.mpc.dt = readDouble(value, key);
    else if (key == "mpc.reference_curvature_sigma_m") c.mpc.reference_curvature_sigma_m = readDouble(value, key);
    else if (key == "mpc.speed_rate_enabled") c.mpc.speed_rate_enabled = readBool(value, key);
    else if (key == "mpc.speed_rate_start_kmh") c.mpc.speed_rate_start = readDouble(value, key) / kmh_per_mps;
    else if (key == "mpc.speed_rate_end_kmh") c.mpc.speed_rate_end = readDouble(value, key) / kmh_per_mps;
    else if (key == "mpc.speed_rate_end_deg_s") c.mpc.speed_rate_end_limit = readDouble(value, key) * deg2rad;
    else if (key == "mpc.grip_switch_enabled" || key == "mpc.grip_state_only" ||
             key == "mpc.grip_preview_s" || key == "rl_reward.w_grip_limited")
        return; // Allow archived configurations from before the tracker was removed.
    else if (key == "mpc.nonlinear_tire") {
        if (!readBool(value, key))
            throw std::invalid_argument("mpc.nonlinear_tire=false is no longer supported; the controller requires the nonlinear tire table");
    }
    else if (key == "mpc.tire_slope_floor") c.mpc.tire_slope_floor = readDouble(value, key);
    else if (key == "mpc.front_relaxation_m") c.mpc.front_relaxation_m = readDouble(value, key);
    else if (key == "mpc.rear_relaxation_m") c.mpc.rear_relaxation_m = readDouble(value, key);

    else if (key == "weights.q_y") c.mpc.q_y = readDouble(value, key);
    else if (key == "weights.q_psi") c.mpc.q_psi = readDouble(value, key);
    else if (key == "weights.q_vy") c.mpc.q_vy = readDouble(value, key);
    else if (key == "weights.q_r") c.mpc.q_r = readDouble(value, key);
    else if (key == "weights.q_tire_slip") c.mpc.q_tire_slip = readDouble(value, key);
    else if (key == "weights.r_steer") c.mpc.r_steer = readDouble(value, key);
    else if (key == "weights.track_course") c.mpc.track_course = readBool(value, key);
    else if (key == "weights.steer_feedforward") c.mpc.steer_feedforward = readBool(value, key);
    else if (key == "weights.r_delta") c.mpc.r_delta = readDouble(value, key);
    else if (key == "weights.r_delta_change") c.mpc.r_delta_change = readDouble(value, key);
    else if (key == "weights.terminal_scale") c.mpc.terminal_scale = readDouble(value, key);
    else if (key == "weights.stage_weight_lambda") c.mpc.stage_weight_lambda = readDouble(value, key);

    else if (key == "constraints.max_steer_deg") {
        c.steer_limit_from_carsim = lower(value) == "carsim";
        if (!c.steer_limit_from_carsim) c.mpc.max_steer = readDouble(value, key) * deg2rad;
    } else if (key == "constraints.max_steer_rate_deg_s") {
        c.mpc.max_steer_rate = lower(value) == "none" ? std::numeric_limits<double>::infinity()
                                                     : readDouble(value, key) * deg2rad;
    }

    else if (key == "solver.rho") c.mpc.admm_rho = readDouble(value, key);
    else if (key == "solver.max_iterations") c.mpc.admm_max_iterations = readInt(value, key);
    else if (key == "solver.primal_tol") c.mpc.admm_primal_tol = readDouble(value, key);
    else if (key == "solver.dual_tol") c.mpc.admm_dual_tol = readDouble(value, key);
    else if (key == "rl.mode") c.rl.mode = lower(value);
    else if (key == "rl.action_profile") c.rl.action_profile = lower(value);
    else if (key == "rl.min_np") c.rl.min_np = readInt(value, key);
    else if (key == "rl.max_np") c.rl.max_np = readInt(value, key);
    else if (key == "rl.nominal_np") c.rl.nominal_np = readInt(value, key);
    else if (key == "rl.align_neutral_to_mpc") c.rl.align_neutral_to_mpc = readBool(value, key);
    else if (key == "rl.np_step") c.rl.np_step = readInt(value, key);
    else if (key == "rl.max_np_change_per_decision") c.rl.max_np_change_per_decision = readInt(value, key);
    else if (key == "rl.smooth_tuning") c.rl.smooth_tuning = readBool(value, key);
    else if (key == "rl.max_weight_ratio_per_decision") c.rl.max_weight_ratio_per_decision = readDouble(value, key);
    else if (key == "rl.decision_steps") c.rl.decision_steps = readInt(value, key);
    else if (key == "rl.discount_gamma") c.rl.discount_gamma = readDouble(value, key);
    else if (key == "rl.grip_demand_clip") c.rl.grip_demand_clip = readDouble(value, key);
    else if (key == "rl.q_y_min") c.rl.weight_min[0] = readDouble(value, key);
    else if (key == "rl.q_y_max") c.rl.weight_max[0] = readDouble(value, key);
    else if (key == "rl.q_psi_min") c.rl.weight_min[1] = readDouble(value, key);
    else if (key == "rl.q_psi_max") c.rl.weight_max[1] = readDouble(value, key);
    else if (key == "rl.q_vy_min") c.rl.weight_min[2] = readDouble(value, key);
    else if (key == "rl.q_vy_max") c.rl.weight_max[2] = readDouble(value, key);
    else if (key == "rl.q_r_min") c.rl.weight_min[3] = readDouble(value, key);
    else if (key == "rl.q_r_max") c.rl.weight_max[3] = readDouble(value, key);
    else if (key == "rl.r_steer_min") c.rl.weight_min[4] = readDouble(value, key);
    else if (key == "rl.r_steer_max") c.rl.weight_max[4] = readDouble(value, key);
    else if (key == "rl.r_delta_min") c.rl.weight_min[5] = readDouble(value, key);
    else if (key == "rl.r_delta_max") c.rl.weight_max[5] = readDouble(value, key);
    else if (key == "rl.q_y_values") c.rl.weight_choices[0] = readWeightChoices(value, key);
    else if (key == "rl.q_psi_values") c.rl.weight_choices[1] = readWeightChoices(value, key);
    else if (key == "rl.r_delta_values") c.rl.weight_choices[5] = readWeightChoices(value, key);
    else if (key == "rl.curvature_preview_s") c.rl.curvature_preview_s = readDouble(value, key);
    else if (key == "rl.road_preview_min_m") c.rl.road_preview_min_m = readDouble(value, key);
    else if (key == "rl.road_preview_max_m") c.rl.road_preview_max_m = readDouble(value, key);
    else if (key == "rl.observation_profile") c.rl.observation_profile = lower(value);
    else if (key == "rl.penalize_qp_failure") c.rl.penalize_qp_failure = readBool(value, key);
    // Older effective configs wrote these fields even for road-preview policies.
    else if (key == "rl.augmented_observation") {
        if (readBool(value, key))
            throw std::invalid_argument("rl.augmented_observation requires the retired legacy observation profile");
    }
    else if (key == "rl.train_mu_min" || key == "rl.train_mu_max") (void)readDouble(value, key);
    else if (key == "rl_reward.tracking_v2") c.rl.reward.tracking_v2 = readBool(value, key);
    else if (key == "rl_reward.reward_scale") c.rl.reward.reward_scale = readDouble(value, key);
    else if (key == "rl_reward.ey_scale_m") c.rl.reward.ey_scale_m = readDouble(value, key);
    else if (key == "rl_reward.epsi_scale_rad") c.rl.reward.epsi_scale_rad = readDouble(value, key);
    else if (key == "rl_reward.w_y") c.rl.reward.w_y = readDouble(value, key);
    else if (key == "rl_reward.w_peak") c.rl.reward.w_peak = readDouble(value, key);
    else if (key == "rl_reward.peak_threshold_m") c.rl.reward.peak_threshold_m = readDouble(value, key);
    else if (key == "rl_reward.w_lateral_growth") c.rl.reward.w_lateral_growth = readDouble(value, key);
    else if (key == "rl_reward.lateral_growth_preview_s")
        c.rl.reward.lateral_growth_preview_s = readDouble(value, key);
    else if (key == "rl_reward.w_psi") c.rl.reward.w_psi = readDouble(value, key);
    else if (key == "rl_reward.w_steer") c.rl.reward.w_steer = readDouble(value, key);
    else if (key == "rl_reward.w_steer_rate") c.rl.reward.w_steer_rate = readDouble(value, key);
    else if (key == "rl_reward.steer_rate_scale_deg_s")
        c.rl.reward.steer_rate_scale_rad_s = deg2rad * readDouble(value, key);
    else if (key == "rl_reward.sideslip_threshold_deg")
        c.rl.reward.sideslip_threshold_rad = deg2rad * readDouble(value, key);
    else if (key == "rl_reward.w_sideslip") c.rl.reward.w_sideslip = readDouble(value, key);
    else if (key == "rl_reward.w_horizon") c.rl.reward.w_horizon = readDouble(value, key);
    else if (key == "rl_reward.w_np_change") c.rl.reward.w_np_change = readDouble(value, key);
    else if (key == "rl_reward.np_change_scale_steps") c.rl.reward.np_change_scale_steps = readDouble(value, key);
    else if (key == "rl_reward.w_vy") c.rl.reward.w_vy = readDouble(value, key);
    else if (key == "rl_reward.w_yaw_error") c.rl.reward.w_yaw_error = readDouble(value, key);
    else if (key == "rl_reward.w_weight_change") c.rl.reward.w_weight_change = readDouble(value, key);
    else if (key == "rl_reward.w_weight_deviation") c.rl.reward.w_weight_deviation = readDouble(value, key);
    else if (key == "rl_reward.failure_penalty") c.rl.reward.failure_penalty = readDouble(value, key);
    else if (key == "rl_reward.qp_failure_penalty")
        c.rl.reward.qp_failure_penalty = readDouble(value, key);
    else if (key == "rl_reward.incomplete_episode_penalty")
        c.rl.reward.incomplete_episode_penalty = readDouble(value, key);
    else throw std::invalid_argument("Unknown configuration key: " + qualified_key);
}

AppConfig loadConfig(const std::filesystem::path& filename) {
    AppConfig result;
    result.source_config_file = std::filesystem::absolute(filename);
    std::set<std::filesystem::path> active_files;
    std::function<void(const std::filesystem::path&)> read_file;
    read_file = [&](const std::filesystem::path& requested) {
    const auto file = std::filesystem::absolute(requested).lexically_normal();
    if (!active_files.insert(file).second) throw std::runtime_error("Circular config inheritance: " + file.string());
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open config file: " + file.string());
    std::string line, section;
    std::set<std::string> keys;
    int line_number = 0;
    bool any_setting = false;
    while (std::getline(in, line)) {
        ++line_number;
        if (line_number == 1 && line.size() >= 3 &&
            static_cast<unsigned char>(line[0]) == 0xef &&
            static_cast<unsigned char>(line[1]) == 0xbb &&
            static_cast<unsigned char>(line[2]) == 0xbf)
            line.erase(0, 3); // UTF-8 BOM generated by some Windows editors.
        line = trim(line);
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        try {
            if (line.front() == '[' && line.back() == ']') {
                section = lower(trim(line.substr(1, line.size() - 2)));
                if (section.empty()) throw std::invalid_argument("Empty section name");
                continue;
            }
            const auto eq = line.find('=');
            if (section.empty() || eq == std::string::npos)
                throw std::invalid_argument("Expected [section] followed by key=value");
            const std::string key = section + "." + lower(trim(line.substr(0, eq)));
            const std::string value = trim(line.substr(eq + 1));
            if (!keys.insert(key).second)
                throw std::invalid_argument("Duplicate key: " + key);
            if (key == "inherit.base") {
                if (any_setting) throw std::invalid_argument("[inherit] base must precede all settings");
                const auto base = (file.parent_path() / value).lexically_normal();
                if (base.parent_path() != file.parent_path())
                    throw std::invalid_argument("Inherited config must be in the same directory");
                read_file(base);
                any_setting = true;
                continue;
            }
            overrideConfig(result, key, value);
            any_setting = true;
        } catch (const std::exception& ex) {
            throw std::runtime_error(file.string() + ":" +
                                     std::to_string(line_number) + ": " + ex.what());
        }
    }
    active_files.erase(file);
    };
    read_file(filename);
    if (result.rl.align_neutral_to_mpc)
        result.rl.nominal_np = result.mpc.np;
    if (!result.tire_data_file.empty() && result.tire_data_file.is_relative())
        result.tire_data_file = std::filesystem::absolute(filename).parent_path() /
                                result.tire_data_file;
    if (!result.carsim.simfile.empty() && result.carsim.simfile.is_relative())
        result.carsim.simfile = std::filesystem::absolute(filename).parent_path() /
                                result.carsim.simfile;
    if (!result.carsim.solver_dll.empty() && result.carsim.solver_dll.is_relative())
        result.carsim.solver_dll = std::filesystem::absolute(filename).parent_path() /
                                   result.carsim.solver_dll;
    validateConfig(result);
    return result;
}

void validateConfig(const AppConfig& c) {
    if (c.experiment.empty()) throw std::invalid_argument("experiment.name cannot be empty");
    if (c.output.empty()) throw std::invalid_argument("simulation.output cannot be empty");
    if (c.plant != "carsim")
        throw std::invalid_argument("simulation.plant must be carsim");
    {
        if (c.carsim.simfile.empty() || c.carsim.solver_dll.empty())
            throw std::invalid_argument("carsim.simfile and carsim.solver_dll are required");
        if (c.carsim.steering_left_index < 0 || c.carsim.steering_right_index < -1 ||
            c.carsim.steering_left_index == c.carsim.steering_right_index)
            throw std::invalid_argument("Invalid CarSim steering IMPORT indices");
        if (c.carsim.steering_wheel_input && c.carsim.steering_right_index != -1)
            throw std::invalid_argument("Steering-wheel input requires steering_right_index=-1");
        positive(c.carsim.steering_gain, "carsim.steering_gain");
        for (const auto& keyword : c.carsim.state_keywords)
            if (keyword.empty()) throw std::invalid_argument("CarSim state keyword cannot be empty");
    }
    if (!c.stop_at_reference_end) {
        positive(c.distance_m, "simulation.distance_m");
        if (c.distance_m > 100000.0) throw std::invalid_argument("Distance is too large");
    }
    const auto& v = c.vehicle;
    positive(v.mass, "mass_kg"); positive(v.iz, "iz_kgm2");
    positive(v.a, "a_m"); positive(v.b, "b_m");
    positive(v.vx, "speed_kmh");
    if (v.vx < 1.0) throw std::invalid_argument("speed_kmh must be >=3.6 for this model");
    positive(v.road_grip_scale, "road_grip_scale");
    if (v.road_grip_scale > 2.0)
        throw std::invalid_argument("road_grip_scale must be <= 2; higher grip needs measured data");
    const auto& p = c.mpc;
    if (p.np < 2 || p.np > 150 || p.nc < 1 || p.nc > p.np)
        throw std::invalid_argument("MPC horizons must satisfy 1 <= Nc <= Np <= 150 and Np >= 2");
    const auto& schedule = c.horizon_schedule;
    if (schedule.short_np != 0 &&
        (schedule.short_np < std::max(2, p.nc) || schedule.short_np >= p.np))
        throw std::invalid_argument("horizon_schedule.short_np must be zero or satisfy Nc <= short_np < mpc.np");
    positive(schedule.lookahead_s, "horizon_schedule.lookahead_s");
    positive(schedule.enter_ratio, "horizon_schedule.enter_ratio");
    nonnegative(schedule.exit_ratio, "horizon_schedule.exit_ratio");
    if (schedule.exit_ratio >= schedule.enter_ratio)
        throw std::invalid_argument("horizon_schedule.exit_ratio must be below enter_ratio");
    positive(p.dt, "mpc.dt_s");
    nonnegative(p.front_relaxation_m, "mpc.front_relaxation_m");
    nonnegative(p.rear_relaxation_m, "mpc.rear_relaxation_m");
    nonnegative(p.speed_rate_start, "mpc.speed_rate_start_kmh");
    positive(p.speed_rate_end, "mpc.speed_rate_end_kmh");
    positive(p.speed_rate_end_limit, "mpc.speed_rate_end_deg_s");
    if (p.speed_rate_end <= p.speed_rate_start)
        throw std::invalid_argument("mpc.speed_rate_end_kmh must exceed speed_rate_start_kmh");
    if (p.dt < 0.005 || p.dt > 0.15)
        throw std::invalid_argument("mpc.dt_s must be between 0.005 and 0.15");
    nonnegative(p.q_y, "q_y"); nonnegative(p.q_psi, "q_psi");
    nonnegative(p.q_vy, "q_vy"); nonnegative(p.q_r, "q_r");
    nonnegative(p.q_tire_slip, "q_tire_slip");
    if (p.q_tire_slip > 0.0 && !(p.front_relaxation_m > 0.0 && p.rear_relaxation_m > 0.0))
        throw std::invalid_argument("weights.q_tire_slip requires front and rear tire relaxation");
    nonnegative(p.r_steer, "r_steer"); nonnegative(p.r_delta, "r_delta");
    nonnegative(p.r_delta_change, "r_delta_change");
    nonnegative(p.reference_curvature_sigma_m, "reference_curvature_sigma_m");
    positive(p.terminal_scale, "terminal_scale");
    if (!std::isfinite(p.stage_weight_lambda) || std::abs(p.stage_weight_lambda) > 5.0)
        throw std::invalid_argument("stage_weight_lambda must be finite and within [-5, 5]");
    if (p.q_y+p.q_psi+p.q_vy+p.q_r+p.q_tire_slip+p.r_steer+p.r_delta+p.r_delta_change <= 0.0)
        throw std::invalid_argument("At least one MPC cost weight must be positive");
    if (!c.steer_limit_from_carsim) positive(p.max_steer, "max_steer_deg");
    if (p.speed_rate_enabled || p.max_steer_rate != std::numeric_limits<double>::infinity())
        positive(p.max_steer_rate, "max_steer_rate_deg_s");
    positive(p.admm_rho, "solver.rho");
    positive(p.admm_primal_tol, "solver.primal_tol");
    positive(p.admm_dual_tol, "solver.dual_tol");
    if (p.admm_max_iterations < 10 || p.admm_max_iterations > 100000)
        throw std::invalid_argument("solver.max_iterations must be 10..100000");
    const auto& rl = c.rl;
    if (rl.mode != "fixed")
        throw std::invalid_argument("C++ policy modes are retired; use the Python bridge for DRL");
    for (std::size_t k = 0; k < rl.weight_min.size(); ++k)
        if (!(std::isfinite(rl.weight_min[k]) && std::isfinite(rl.weight_max[k]) &&
              rl.weight_min[k] > 0.0 && rl.weight_max[k] > rl.weight_min[k] &&
              rl.weight_max[k] / rl.weight_min[k] <= 100.0))
            throw std::invalid_argument("RL absolute Q/R bounds must be positive, increasing, and have ratio <= 100");
    for (const auto& choices : rl.weight_choices) {
        if (choices.empty()) continue;
        if (choices.size() < 2 ||
            std::any_of(choices.begin(), choices.end(), [](double value) {
                return !std::isfinite(value) || value <= 0.0;
            }) ||
            std::adjacent_find(choices.begin(), choices.end(), std::greater_equal<double>()) != choices.end() ||
            choices.back() / choices.front() > 100.0)
            throw std::invalid_argument("RL weight arrays must have at least two positive, increasing values with ratio <= 100");
    }
    if (rl.action_profile != "full" && rl.action_profile != "compact" && rl.action_profile != "np_only")
        throw std::invalid_argument("rl.action_profile must be full, compact or np_only");
    if (rl.observation_profile != "road_preview" && rl.observation_profile != "road_preview_v2" &&
        rl.observation_profile != "road_preview_joint" && rl.observation_profile != "road_preview_phase_v1")
        throw std::invalid_argument("Invalid rl.observation_profile");
    if (rl.observation_profile == "road_preview_phase_v1" && !rl.reward.waveBalance())
        throw std::invalid_argument("Phase observation requires frozen wave geometry");
    if (rl.weight_action_mode != "legacy" && rl.weight_action_mode != "continuous_weights")
        throw std::invalid_argument("Invalid rl.weight_action_mode");
    if (rl.policy_action_names.empty()) {
        if (rl.policy_action_dims < 2 || rl.policy_action_dims > 4)
            throw std::invalid_argument("Legacy policy_action_dims must be 2, 3 or 4");
    } else {
        std::string compact;
        for (char ch : rl.policy_action_names)
            if (!std::isspace(static_cast<unsigned char>(ch)) && ch != '[' && ch != ']' && ch != '\'' && ch != '"') compact += ch;
        const std::set<std::string> supported{"q_y", "q_y,q_psi", "q_y,q_psi,r_delta", "np,q_y", "np,q_y,q_psi", "np,q_y,q_psi,r_delta"};
        const int dims = 1 + static_cast<int>(std::count(compact.begin(), compact.end(), ','));
        if (!supported.count(compact) || dims != rl.policy_action_dims)
            throw std::invalid_argument("Invalid policy_action_names or dimension mismatch");
    }
    if (rl.reward.mode != "legacy" && !rl.reward.jointTracking())
        throw std::invalid_argument("Invalid rl_reward.mode");
    if (rl.reward.waveBalance()) {
        const auto& r = rl.reward;
        const auto valid = [](double value) { return std::isfinite(value) && value > 0.0; };
        if (!(r.wave_bounds[0] >= 0.0 && r.wave_bounds[0] < r.wave_bounds[1] &&
              r.wave_bounds[1] < r.wave_bounds[2] && std::isfinite(r.wave_bounds[2])) ||
            !std::all_of(r.wave_rmse_refs.begin(), r.wave_rmse_refs.end(), valid) ||
            !std::all_of(r.wave_peak_refs.begin(), r.wave_peak_refs.end(), valid) ||
            (r.phaseBalance() && !std::all_of(r.wave_mae_refs.begin(), r.wave_mae_refs.end(), valid)) ||
            (r.constrainedPhaseBalance() &&
             (!std::all_of(r.wave_constraint_weights.begin(), r.wave_constraint_weights.end(), valid) ||
              !std::all_of(r.wave_constraint_mae_scale.begin(), r.wave_constraint_mae_scale.end(), valid) ||
              !std::all_of(r.wave_constraint_rmse_scale.begin(), r.wave_constraint_rmse_scale.end(), valid))) ||
            !valid(r.w_wave_tracking) || !valid(r.w_wave_peak))
            throw std::invalid_argument("Invalid wave-balance reward parameters");
    }
    if (rl.min_np < 2 ||
        rl.max_np > 150 || rl.max_np <= rl.min_np)
        throw std::invalid_argument("RL horizons require 2 <= min_np < max_np <= 150");
    if (rl.nominal_np <= rl.min_np || rl.nominal_np >= rl.max_np)
        throw std::invalid_argument("rl.nominal_np must lie strictly inside RL min_np..max_np");
    if (rl.np_step < 1 || (rl.max_np - rl.min_np) % rl.np_step != 0 ||
        (rl.nominal_np - rl.min_np) % rl.np_step != 0)
        throw std::invalid_argument("RL nominal and maximum Np must align with min_np and np_step");
    if (rl.align_neutral_to_mpc) {
        const auto neutral = neutralRlAction(rl);
        if (neutral.np != p.np || rl.min_np < p.nc ||
            std::abs(neutral.q_y - p.q_y) > 1e-9 ||
            std::abs(neutral.q_psi - p.q_psi) > 1e-9 ||
            std::abs(neutral.r_delta - p.r_delta) > 1e-9)
            throw std::invalid_argument("RL neutral Np and weight centers must match the base MPC; min_np must cover Nc");
    }
    if (rl.max_np_change_per_decision < 0 || rl.max_np_change_per_decision > 150)
        throw std::invalid_argument("rl.max_np_change_per_decision must be 0..150");
    if (rl.max_np_change_per_decision > 0 && rl.max_np_change_per_decision < rl.np_step)
        throw std::invalid_argument("A nonzero RL horizon slew limit must allow at least one np_step");
    if (rl.action_execution_mode != "absolute_log_slew_v2") {
        if ((!rl.incrementalNp() && !rl.incrementalWeights()) || rl.policy_action_dims != 4 ||
            rl.weight_action_mode != "continuous_weights" || rl.observation_profile != "road_preview_joint" ||
            !rl.align_neutral_to_mpc || rl.max_np_change_per_decision != 2 || 2 % rl.np_step != 0)
            throw std::invalid_argument("Incremental execution requires the four-coordinate joint observation and aligned Np grid");
    }
    if (!(rl.max_weight_ratio_per_decision > 1.0 && rl.max_weight_ratio_per_decision <= 2.0))
        throw std::invalid_argument("rl.max_weight_ratio_per_decision must be in (1, 2]");
    if (rl.decision_steps < 1 || rl.decision_steps > 100)
        throw std::invalid_argument("Invalid RL decision_steps");
    if (!(rl.discount_gamma > 0.0 && rl.discount_gamma <= 1.0))
        throw std::invalid_argument("rl.discount_gamma must be in (0, 1]");
    positive(rl.grip_demand_clip, "rl.grip_demand_clip");
    if (rl.grip_demand_clip != 3.0 && rl.grip_demand_clip != 4.0)
        throw std::invalid_argument("rl.grip_demand_clip must be 3 or 4");
    if (rl.grip_demand_clip != 3.0 && rl.action_profile != "compact")
        throw std::invalid_argument("non-default grip demand observation requires compact policy");
    positive(rl.curvature_preview_s, "rl.curvature_preview_s");
    if (rl.curvature_preview_s > 10.0)
        throw std::invalid_argument("rl.curvature_preview_s must be <= 10 s");
    nonnegative(rl.road_preview_min_m, "rl.road_preview_min_m");
    nonnegative(rl.road_preview_max_m, "rl.road_preview_max_m");
    if (rl.road_preview_max_m > 0.0 && rl.road_preview_max_m < rl.road_preview_min_m)
        throw std::invalid_argument("rl.road_preview_max_m must be zero or at least road_preview_min_m");
    positive(rl.reward.reward_scale, "rl_reward.reward_scale");
    positive(rl.reward.ey_scale_m, "rl_reward.ey_scale_m");
    positive(rl.reward.heading_scale_rad, "rl_reward.heading_scale_rad");
    nonnegative(rl.reward.w_heading, "rl_reward.w_heading");
    nonnegative(rl.reward.w_course, "rl_reward.w_course");
    positive(rl.reward.epsi_scale_rad, "rl_reward.epsi_scale_rad");
    nonnegative(rl.reward.w_y, "rl_reward.w_y");
    nonnegative(rl.reward.w_peak, "rl_reward.w_peak");
    positive(rl.reward.peak_threshold_m, "rl_reward.peak_threshold_m");
    nonnegative(rl.reward.w_lateral_growth, "rl_reward.w_lateral_growth");
    positive(rl.reward.lateral_growth_preview_s, "rl_reward.lateral_growth_preview_s");
    nonnegative(rl.reward.w_psi, "rl_reward.w_psi");
    nonnegative(rl.reward.w_steer, "rl_reward.w_steer");
    nonnegative(rl.reward.w_steer_rate, "rl_reward.w_steer_rate");
    positive(rl.reward.steer_rate_scale_rad_s, "rl_reward.steer_rate_scale_deg_s");
    positive(rl.reward.sideslip_threshold_rad, "rl_reward.sideslip_threshold_deg");
    nonnegative(rl.reward.w_sideslip, "rl_reward.w_sideslip");
    nonnegative(rl.reward.w_horizon, "rl_reward.w_horizon");
    nonnegative(rl.reward.w_np_change, "rl_reward.w_np_change");
    nonnegative(rl.reward.np_change_scale_steps, "rl_reward.np_change_scale_steps");
    if (rl.reward.np_change_scale_steps > 0.0 && !rl.reward.jointTracking())
        throw std::invalid_argument("rl_reward.np_change_scale_steps requires joint tracking");
    nonnegative(rl.reward.w_vy, "rl_reward.w_vy");
    nonnegative(rl.reward.w_yaw_error, "rl_reward.w_yaw_error");
    nonnegative(rl.reward.w_weight_change, "rl_reward.w_weight_change");
    nonnegative(rl.reward.w_weight_deviation, "rl_reward.w_weight_deviation");
    positive(rl.reward.failure_penalty, "rl_reward.failure_penalty");
    nonnegative(rl.reward.qp_failure_penalty, "rl_reward.qp_failure_penalty");
    nonnegative(rl.reward.incomplete_episode_penalty,
                "rl_reward.incomplete_episode_penalty");
    if (rl.reward.w_y + rl.reward.w_psi + rl.reward.w_steer +
        rl.reward.w_steer_rate + rl.reward.w_horizon +
        rl.reward.w_np_change <= 0.0)
        throw std::invalid_argument("At least one RL reward weight must be positive");
}

void resolveReferenceEnd(AppConfig& c, const DoubleLaneChange& reference) {
    if (!c.stop_at_reference_end) return;
    c.distance_m = reference.at(0.0).x_max;
    positive(c.distance_m, "Reference end station");
    if (c.distance_m > 100000.0) throw std::invalid_argument("Reference end station is too large");
    c.stop_at_reference_end = false;
}

std::string configToIni(const AppConfig& c) {
    std::ostringstream out;
    out << std::setprecision(17) << std::boolalpha;
    out << "# Effective controller inputs and observed CarSim model parameters.\n";
    out << "# Vehicle and tire values below are read from this run's CarSim solver echo.\n"
           "# speed_kmh is the observed initial speed, not a speed command.\n"
           "# CarSim vehicle/tire source: carsim_native/LastRun_echo.par\n"
           "# CarSim road, speed and path source: carsim_native/Run_all.par\n";
    out
        << "[experiment]\nname = " << c.experiment << "\n\n"
        << "[simulation]\ndistance_m = ";
    if (c.stop_at_reference_end) out << "reference_end";
    else out << c.distance_m;
    out << "\noutput = " << c.output.generic_string()
        << "\nopen_report = " << c.open_report
        << "\nplant = " << c.plant << "\n\n"
        << "[carsim]\nsimfile = " << c.carsim.simfile.generic_string()
        << "\nsolver_dll = " << c.carsim.solver_dll.generic_string()
        << "\nsync_browser_result = " << c.carsim.sync_browser_result
        << "\nsteering_left_index = " << c.carsim.steering_left_index
        << "\nsteering_right_index = " << c.carsim.steering_right_index
        << "\nsteering_gain = " << c.carsim.steering_gain
        << "\nsteering_input = " << (c.carsim.steering_wheel_input ? "steering_wheel" : "road_wheels")
        << "\nx_keyword = " << c.carsim.state_keywords[0]
        << "\ny_keyword = " << c.carsim.state_keywords[1]
        << "\nyaw_keyword = " << c.carsim.state_keywords[2]
        << "\nvx_keyword = " << c.carsim.state_keywords[3]
        << "\nvy_keyword = " << c.carsim.state_keywords[4]
        << "\nyaw_rate_keyword = " << c.carsim.state_keywords[5] << "\n\n"
        << "[vehicle]\nmass_kg = " << c.vehicle.mass
        << "\niz_kgm2 = " << c.vehicle.iz
        << "\na_m = " << c.vehicle.a
        << "\nb_m = " << c.vehicle.b
        << std::setprecision(15)
        << "\nspeed_kmh = " << c.vehicle.vx * kmh_per_mps
        << std::setprecision(17)
        << "\n\n"
        << "[tire]\ndata_file = " << c.tire_data_file.generic_string()
        << "\nroad_grip_scale = " << c.vehicle.road_grip_scale << "\n\n"
        << "[mpc]\nnp = " << c.mpc.np
        << "\nnc = " << c.mpc.nc
        << "\ndt_s = " << c.mpc.dt
        << "\nreference_curvature_sigma_m = " << c.mpc.reference_curvature_sigma_m
        << "\nspeed_rate_enabled = " << c.mpc.speed_rate_enabled
        << "\nspeed_rate_start_kmh = " << c.mpc.speed_rate_start * kmh_per_mps
        << "\nspeed_rate_end_kmh = " << c.mpc.speed_rate_end * kmh_per_mps
        << "\nspeed_rate_end_deg_s = " << c.mpc.speed_rate_end_limit / deg2rad
        << "\nnonlinear_tire = true"
        << "\ntire_slope_floor = " << c.mpc.tire_slope_floor
        << "\nfront_relaxation_m = " << c.mpc.front_relaxation_m
        << "\nrear_relaxation_m = " << c.mpc.rear_relaxation_m << "\n\n"
        << "[horizon_schedule]\nshort_np = " << c.horizon_schedule.short_np
        << "\nlookahead_s = " << c.horizon_schedule.lookahead_s
        << "\nenter_ratio = " << c.horizon_schedule.enter_ratio
        << "\nexit_ratio = " << c.horizon_schedule.exit_ratio << "\n\n"
        << "[weights]\nq_y = " << c.mpc.q_y
        << "\nq_psi = " << c.mpc.q_psi
        << "\nq_vy = " << c.mpc.q_vy
        << "\nq_r = " << c.mpc.q_r
        << "\nq_tire_slip = " << c.mpc.q_tire_slip
        << "\nr_steer = " << c.mpc.r_steer
        << "\ntrack_course = " << c.mpc.track_course
        << "\nsteer_feedforward = " << c.mpc.steer_feedforward
        << "\nr_delta = " << c.mpc.r_delta
        << "\nr_delta_change = " << c.mpc.r_delta_change
        << "\nterminal_scale = " << c.mpc.terminal_scale
        << "\nstage_weight_lambda = " << c.mpc.stage_weight_lambda << "\n\n"
        << "[constraints]\nmax_steer_deg = ";
    if (c.steer_limit_from_carsim) out << "carsim";
    else out << c.mpc.max_steer / deg2rad;
    out << "\nmax_steer_rate_deg_s = ";
    if (std::isfinite(c.mpc.max_steer_rate)) out << c.mpc.max_steer_rate / deg2rad;
    else out << "none";
    out << "\n\n"
        << "[solver]\nrho = " << c.mpc.admm_rho
        << "\nmax_iterations = " << c.mpc.admm_max_iterations
        << "\nprimal_tol = " << c.mpc.admm_primal_tol
        << "\ndual_tol = " << c.mpc.admm_dual_tol << '\n';
    out << "\n[rl]\nmode = " << c.rl.mode
        << "\naction_profile = " << c.rl.action_profile
        << "\nmin_np = " << c.rl.min_np
        << "\nmax_np = " << c.rl.max_np
        << "\nnominal_np = " << c.rl.nominal_np
        << "\nalign_neutral_to_mpc = " << c.rl.align_neutral_to_mpc
        << "\nnp_step = " << c.rl.np_step
        << "\nmax_np_change_per_decision = " << c.rl.max_np_change_per_decision
        << "\nsmooth_tuning = " << c.rl.smooth_tuning
        << "\nmax_weight_ratio_per_decision = " << c.rl.max_weight_ratio_per_decision
        << "\ndecision_steps = " << c.rl.decision_steps
        << "\ndiscount_gamma = " << c.rl.discount_gamma
        << "\nq_y_min = " << c.rl.weight_min[0]
        << "\nq_y_max = " << c.rl.weight_max[0]
        << "\nq_psi_min = " << c.rl.weight_min[1]
        << "\nq_psi_max = " << c.rl.weight_max[1]
        << "\nq_vy_min = " << c.rl.weight_min[2]
        << "\nq_vy_max = " << c.rl.weight_max[2]
        << "\nq_r_min = " << c.rl.weight_min[3]
        << "\nq_r_max = " << c.rl.weight_max[3]
        << "\nr_steer_min = " << c.rl.weight_min[4]
        << "\nr_steer_max = " << c.rl.weight_max[4]
        << "\nr_delta_min = " << c.rl.weight_min[5]
        << "\nr_delta_max = " << c.rl.weight_max[5]
        << "\ncurvature_preview_s = " << c.rl.curvature_preview_s
        << "\nroad_preview_min_m = " << c.rl.road_preview_min_m
        << "\nroad_preview_max_m = " << c.rl.road_preview_max_m
        << "\nobservation_profile = " << c.rl.observation_profile
        << "\nweight_action_mode = " << c.rl.weight_action_mode
        << "\npolicy_action_dims = " << c.rl.policy_action_dims
        << "\npolicy_action_names = " << c.rl.policy_action_names
        << "\ngrip_demand_clip = " << c.rl.grip_demand_clip
        << "\npenalize_qp_failure = " << c.rl.penalize_qp_failure
        << std::setprecision(15)
        << std::setprecision(17) << '\n';
    const auto write_choices = [&](const char* key, std::size_t k) {
        const auto& choices = c.rl.weight_choices[k];
        if (choices.empty()) return;
        out << key << " = " << choices.front();
        for (std::size_t i = 1; i < choices.size(); ++i) out << ", " << choices[i];
        out << '\n';
    };
    if (c.rl.action_execution_mode != "absolute_log_slew_v2")
        out << "action_execution_mode = " << c.rl.action_execution_mode << '\n';
    write_choices("q_y_values", 0);
    write_choices("q_psi_values", 1);
    write_choices("r_delta_values", 5);
    out << "\n[rl_reward]\ntracking_v2 = " << c.rl.reward.tracking_v2
        << "\nmode = " << c.rl.reward.mode
        << "\nw_heading = " << c.rl.reward.w_heading
        << "\nw_course = " << c.rl.reward.w_course
        << "\nheading_scale_rad = " << c.rl.reward.heading_scale_rad
        << "\nsquared_lateral_reward = " << c.rl.reward.squared_lateral_reward
        << "\nreward_scale = " << c.rl.reward.reward_scale
        << "\ney_scale_m = " << c.rl.reward.ey_scale_m
        << "\nepsi_scale_rad = " << c.rl.reward.epsi_scale_rad
        << "\nw_y = " << c.rl.reward.w_y
        << "\nw_peak = " << c.rl.reward.w_peak
        << "\npeak_threshold_m = " << c.rl.reward.peak_threshold_m
        << "\nw_lateral_growth = " << c.rl.reward.w_lateral_growth
        << "\nlateral_growth_preview_s = " << c.rl.reward.lateral_growth_preview_s
        << "\nw_psi = " << c.rl.reward.w_psi
        << "\nw_steer = " << c.rl.reward.w_steer
        << "\nw_steer_rate = " << c.rl.reward.w_steer_rate
        << "\nsteer_rate_scale_deg_s = " << c.rl.reward.steer_rate_scale_rad_s / deg2rad
        << "\nsideslip_threshold_deg = " << c.rl.reward.sideslip_threshold_rad / deg2rad
        << "\nw_sideslip = " << c.rl.reward.w_sideslip
        << "\nw_horizon = " << c.rl.reward.w_horizon
        << "\nw_np_change = " << c.rl.reward.w_np_change
        << "\nnp_change_scale_steps = " << c.rl.reward.np_change_scale_steps
        << "\nw_vy = " << c.rl.reward.w_vy
        << "\nw_yaw_error = " << c.rl.reward.w_yaw_error
        << "\nw_weight_change = " << c.rl.reward.w_weight_change
        << "\nw_weight_deviation = " << c.rl.reward.w_weight_deviation
        << "\nfailure_penalty = " << c.rl.reward.failure_penalty
        << "\nqp_failure_penalty = " << c.rl.reward.qp_failure_penalty
        << "\nincomplete_episode_penalty = "
        << c.rl.reward.incomplete_episode_penalty << '\n';
    if (c.rl.reward.waveBalance()) {
        out << "wave_start_m = " << c.rl.reward.wave_bounds[0] << '\n';
        out << "wave_split_m = " << c.rl.reward.wave_bounds[1] << '\n';
        out << "wave_end_m = " << c.rl.reward.wave_bounds[2] << '\n';
        out << "wave_rmse_1_m = " << c.rl.reward.wave_rmse_refs[0] << '\n';
        out << "wave_rmse_2_m = " << c.rl.reward.wave_rmse_refs[1] << '\n';
        out << "wave_peak_1_m = " << c.rl.reward.wave_peak_refs[0] << '\n';
        out << "wave_peak_2_m = " << c.rl.reward.wave_peak_refs[1] << '\n';
        if (c.rl.reward.phaseBalance()) {
            out << "wave_mae_1_m = " << c.rl.reward.wave_mae_refs[0] << '\n';
            out << "wave_mae_2_m = " << c.rl.reward.wave_mae_refs[1] << '\n';
        }
        if (c.rl.reward.constrainedPhaseBalance()) {
            out << "wave_constraint_peak = " << c.rl.reward.wave_constraint_weights[0] << '\n';
            out << "wave_constraint_mae = " << c.rl.reward.wave_constraint_weights[1] << '\n';
            out << "wave_constraint_rmse = " << c.rl.reward.wave_constraint_weights[2] << '\n';
            for (std::size_t i=0; i<2; ++i) {
                out << "wave_constraint_mae_scale_" << i+1 << " = " << c.rl.reward.wave_constraint_mae_scale[i] << '\n';
                out << "wave_constraint_rmse_scale_" << i+1 << " = " << c.rl.reward.wave_constraint_rmse_scale[i] << '\n';
            }
        }
        out << "w_wave_tracking = " << c.rl.reward.w_wave_tracking << '\n';
        out << "w_wave_peak = " << c.rl.reward.w_wave_peak << '\n';
    }
    return out.str();
}

std::filesystem::path locateDefaultConfig(const std::filesystem::path& executable) {
    auto checkAncestors = [](std::filesystem::path p) -> std::filesystem::path {
        for (int i = 0; i < 7; ++i) {
            auto candidate = p / "configs" / "default.ini";
            if (std::filesystem::is_regular_file(candidate))
                return std::filesystem::absolute(candidate);
            if (p == p.parent_path() || p.empty()) break;
            p = p.parent_path();
        }
        return {};
    };
    auto from_cwd = checkAncestors(std::filesystem::current_path());
    if (!from_cwd.empty()) return from_cwd;
    auto from_exe = checkAncestors(std::filesystem::absolute(executable).parent_path());
    if (!from_exe.empty()) return from_exe;
    throw std::runtime_error(
        "Cannot find configs/default.ini. Run from project folder or pass --config PATH");
}
