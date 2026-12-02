#include "config.h"
#include "carsim_plant.h"
#include "mpc.h"
#include "reference.h"
#include "vehicle.h"
#include "rl.h"
#include "visualization.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
DoubleLaneChange testReference() {
    const auto path = std::filesystem::temp_directory_path() / "mpc_carsim_reference_fixture.par";
    {
        std::ofstream out(path);
        out << "set_description path_id Straight East\nLTARG_TABLE SPLINE_FLAT\n"
               "0, 0\n40, 0\n60, 3\n80, 3\n100, -1\n150, -1\nENDTABLE\n";
    }
    auto ref = DoubleLaneChange::fromCarSimParsfile(path);
    std::filesystem::remove(path);
    require(std::abs(ref.at(150).y + 1.0) < 1e-12, "CarSim path endpoint incorrect");
    require(ref.at(-1).x_min == 0.0 && ref.at(151).x_max == 150.0,
            "Reference table plot bounds were not preserved");
    AppConfig config;
    overrideConfig(config, "simulation.distance_m", "reference_end");
    resolveReferenceEnd(config, ref);
    require(config.distance_m == 150.0, "Automatic stop did not use the reference endpoint");
    overrideConfig(config, "simulation.distance_m", "100");
    resolveReferenceEnd(config, ref);
    require(config.distance_m == 100.0, "Explicit stop did not override the reference endpoint");
    {
        std::ofstream out(path);
        out << "set_description path_id Straight East\nLTARG_TABLE SPLINE_FLAT\n";
        for (int x = 0; x <= 10; ++x) out << x << ", 0\n";
        out << "11, 0.002\n12, 0.0024\n13, 0.0029\n14, 0.0035\n20, 0.0111\nENDTABLE\n";
    }
    const auto quantized = DoubleLaneChange::fromCarSimParsfile(path);
    std::filesystem::remove(path);
    const auto native = quantized.at(10.0);
    require(quantized.controlCurvature(10.0, 0.0) == native.curvature &&
            std::abs(quantized.controlCurvature(10.0, 3.0)) < 0.25 * std::abs(native.curvature) &&
            quantized.at(11.0).y == 0.002,
            "Curvature preview must suppress entry quantization and preserve the native target");
    return ref;
}
void testTireZeroLoadColumn() {
    const auto path = std::filesystem::temp_directory_path() /
        "mpc_tire_zero_load_fixture.csv";
    {
        std::ofstream out(path);
        out << "slip_deg,0,100,200\n0,0,0,0\n1,0,10,20\n2,0,15,30\n";
    }
    TireTable tire(path);
    std::filesystem::remove(path);
    constexpr double rad = 3.14159265358979323846 / 180.0;
    require(std::abs(tire.lateralForce(rad, 95.0) - 9.5) < 1e-10 &&
            tire.lateralForce(rad, 0.0) == 0.0,
            "CarSim zero-load column should interpolate within the tire table");
    require(std::abs(tire.peakLateralSlip(95.0) - 2.0 * rad) < 1e-12,
            "Tire force-peak slip must use radians");
    bool rejected = false;
    try { (void)tire.lateralForce(rad, 210.0); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Tire loads beyond the CarSim table must be rejected");
    rejected = false;
    try { (void)tire.lateralForce(3.0 * rad, 95.0); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Tire slip beyond the CarSim table must be rejected");
}
void testConfig() {
    auto config = loadConfig(std::string(PROJECT_SOURCE_DIR) + "/configs/default.ini");
    require(config.mpc.track_course && config.mpc.np >= config.mpc.nc &&
            config.mpc.dt == 0.04 && config.mpc.q_tire_slip == 4000.0 &&
            config.mpc.front_relaxation_m == 0.40 && config.mpc.rear_relaxation_m == 0.30 &&
            config.mpc.q_y > 0.0 && config.mpc.q_psi == 2800.0 &&
            config.mpc.q_vy == 650.0 && config.mpc.q_r == 150.0 &&
            config.mpc.r_steer == 33000.0 && config.mpc.steer_feedforward &&
            config.mpc.r_delta > 0.0 && config.mpc.r_delta_change == 960000.0 &&
            config.mpc.terminal_scale == 1.0 && config.mpc.stage_weight_lambda == 0.0,
            "Default incremental MPC did not load configured base weights");
    require(config.plant == "carsim" && !config.carsim.sync_browser_result,
            "CarSim default configuration incorrect");
    require(!config.stop_at_reference_end && config.distance_m == 120.0 &&
            config.steer_limit_from_carsim && !config.mpc.speed_rate_enabled &&
            config.mpc.reference_curvature_sigma_m == 2.5 &&
            std::isinf(effectiveSteerRate(config.mpc, 95.0 / 3.6)),
            "Fixed MPC must use the CarSim wheel range without an actuator slew limit");
    const auto rl_config = loadConfig(std::string(TEST_LEGACY_CONFIG_DIR) + "/carsim_python_rl.ini");
    const auto& a = config.mpc;
    const auto& b = rl_config.mpc;
    require(!rl_config.stop_at_reference_end && rl_config.distance_m == config.distance_m &&
            rl_config.rl.align_neutral_to_mpc && a.np == b.np && a.nc == b.nc &&
            a.q_y == b.q_y && a.q_psi == b.q_psi && a.r_delta == b.r_delta,
            "Training and fixed MPC must share the base parameters and 120 m endpoint");
    require(rl_config.steer_limit_from_carsim && b.reference_curvature_sigma_m == a.reference_curvature_sigma_m &&
            b.track_course && b.usesTireRelaxation() && b.np == rl_config.rl.nominal_np &&
            b.nc <= rl_config.rl.min_np && b.tire_slope_floor == a.tire_slope_floor &&
            std::isinf(b.max_steer_rate) &&
            b.q_vy == a.q_vy && b.q_r == a.q_r && b.q_tire_slip == a.q_tire_slip &&
            b.r_steer == a.r_steer &&
            b.steer_feedforward && b.r_delta_change == a.r_delta_change,
            "Discrete Python policy must use the calibrated fixed MPC model");
    require(a.dt == b.dt && a.terminal_scale == b.terminal_scale &&
            a.stage_weight_lambda == b.stage_weight_lambda &&
            a.admm_rho == b.admm_rho && a.admm_max_iterations == b.admm_max_iterations &&
            a.admm_primal_tol == b.admm_primal_tol && a.admm_dual_tol == b.admm_dual_tol,
            "Fixed and Python MPC shared settings differ");
    auto schedule = config.mpc;
    schedule.speed_rate_enabled = true;
    schedule.max_steer_rate = 1.0;
    schedule.speed_rate_start = 60.0 / 3.6;
    schedule.speed_rate_end = 120.0 / 3.6;
    schedule.speed_rate_end_limit = 5.0 * 3.14159265358979323846 / 180.0;
    require(std::abs(effectiveSteerRate(schedule, 60.0 / 3.6) - schedule.max_steer_rate) < 1e-12 &&
            std::abs(effectiveSteerRate(schedule, 120.0 / 3.6) - schedule.speed_rate_end_limit) < 1e-12 &&
            effectiveSteerRate(schedule, 90.0 / 3.6) < schedule.max_steer_rate &&
            effectiveSteerRate(schedule, 90.0 / 3.6) > schedule.speed_rate_end_limit,
            "Speed-dependent steering rate interpolation incorrect");
    schedule.speed_rate_enabled = false;
    require(effectiveSteerRate(schedule, 120.0 / 3.6) == schedule.max_steer_rate,
            "Disabled speed-dependent limit changed physical steering rate");
    overrideConfig(config, "mpc.np", "30");
    overrideConfig(config, "mpc.nc", "10");
    overrideConfig(config, "weights.q_y", "250");
    overrideConfig(config, "rl.max_np_change_per_decision", "2");
    overrideConfig(config, "rl.smooth_tuning", "true");
    overrideConfig(config, "rl.train_speed_min_kmh", "36"); // archived setting
    overrideConfig(config, "rl.tuning_ay_start_mps2", "0.35"); // archived setting
    overrideConfig(config, "rl.augmented_observation", "false"); // archived effective config
    overrideConfig(config, "rl.train_mu_min", "0.3");
    overrideConfig(config, "rl.train_mu_max", "0.9");
    validateConfig(config);
    require(config.mpc.np == 30 && config.mpc.nc == 10 && config.mpc.q_y == 250 &&
            config.rl.max_np_change_per_decision == 2 && config.rl.smooth_tuning,
            "MPC or RL override incorrect");
    const auto saved = configToIni(config);
    require(saved.find("[carsim]") != std::string::npos &&
            saved.find("max_np_change_per_decision = 2") != std::string::npos &&
            saved.find("smooth_tuning = true") != std::string::npos &&
            saved.find("train_speed_min_kmh") == std::string::npos &&
            saved.find("tuning_ay_start_mps2") == std::string::npos &&
            saved.find("augmented_observation") == std::string::npos &&
            saved.find("train_mu_") == std::string::npos &&
            saved.find("max_speed_drop") == std::string::npos &&
            saved.find("[reference]") == std::string::npos,
            "Effective config retained legacy plant settings");
    const auto fixture = std::filesystem::temp_directory_path() /
        ("mpc_config_inherit_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(fixture);
    const auto write = [](const std::filesystem::path& path, const std::string& content) {
        std::ofstream out(path, std::ios::binary);
        out << content;
        if (!out) throw std::runtime_error("Cannot write config fixture");
    };
    config.mpc.np = 21;
    config.mpc.q_y = 432;
    write(fixture / "base.ini", configToIni(config));
    write(fixture / "overlay.ini", "[inherit]\nbase = base.ini\n[mpc]\nnonlinear_tire = true\n");
    auto inherited = loadConfig(fixture / "overlay.ini");
    require(inherited.mpc.np == 21 && inherited.mpc.q_y == 432,
            "Inherited values or overlay incorrect");
    config.mpc.np = 22;
    config.mpc.q_y = 321;
    write(fixture / "base.ini", configToIni(config));
    inherited = loadConfig(fixture / "overlay.ini");
    require(inherited.mpc.np == 22 && inherited.mpc.q_y == 321,
            "Changed base configuration was not reloaded");
    bool linear_rejected = false;
    try { overrideConfig(config, "mpc.nonlinear_tire", "false"); }
    catch (const std::invalid_argument&) { linear_rejected = true; }
    require(linear_rejected, "Removed linear-tire mode was accepted");
    write(fixture / "legacy.ini", "[inherit]\nbase = base.ini\n[rl]\nobservation_profile = legacy\n");
    bool legacy_rejected = false;
    try { loadConfig(fixture / "legacy.ini"); }
    catch (const std::invalid_argument&) { legacy_rejected = true; }
    require(legacy_rejected, "Retired observation profile was accepted");
    write(fixture / "cycle.ini", "[inherit]\nbase = cycle.ini\n");
    bool cycle_rejected = false;
    try { loadConfig(fixture / "cycle.ini"); } catch (const std::runtime_error&) { cycle_rejected = true; }
    require(cycle_rejected, "Circular configuration inheritance accepted");
    std::filesystem::remove_all(fixture);
    bool rejected = false;
    try { overrideConfig(config, "simulation.plant", "bicycle"); validateConfig(config); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Legacy bicycle mode accepted");
    std::cout << "PASS: CarSim configuration\n";
}void testCarSimBrowserResultSync() {
    const auto temp = std::filesystem::temp_directory_path();
    const auto root = temp / ("mpc_carsim_browser_sync_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto gui = root / "Results" / "Run_fixture";
    const auto archive = root / "archive";
    std::filesystem::create_directories(gui);
    std::filesystem::create_directories(archive);
    const auto write = [](const std::filesystem::path& path, const std::string& value) {
        std::ofstream out(path, std::ios::binary);
        out << value;
        if (!out) throw std::runtime_error("Cannot write Browser sync test fixture");
    };
    const auto read = [](const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    };
    const auto simfile = root / "simfile.sim";
    write(simfile, "SIMFILE\nSET_MACRO $(ROOT)$ Run_fixture\nDATADIR " + root.string() +
          "\nINPUT Results\\$(ROOT)$\\Run_all.par\n"
          "FILEBASE Results\\$(ROOT)$\\LastRun\nPORTS_EXP 1,20\nEND\n");
    write(gui / "Run_all.par", "PARSFILE\nSPEED_TARGET_CONSTANT 30\nEND\n");
    write(archive / "Run_visualizer.par", read(gui / "Run_all.par"));
    write(archive / "LastRun.vs", "new header");
    write(archive / "LastRun.vsb", "new data");
    write(archive / "LastRun_echo.par", "new echo");
    write(archive / "LastRun_end.par", "new end");
    write(archive / "LastRun_log.txt", "new log");
    write(gui / "LastRun.vs", "old header");
    write(gui / "LastRun.vsb", "old data");
    const auto published = syncCarSimBrowserResult(simfile, archive);
    require(published == gui / "LastRun.vs" && read(published) == "new header" &&
            read(gui / "LastRun.vsb") == "new data", "Browser cache sync failed");
    require(read(archive / "browser_previous_cache" / "LastRun.vs") == "old header" &&
            read(archive / "browser_previous_cache" / "LastRun.vsb") == "old data",
            "Previous Browser output was not archived");
    write(gui / "Run_all.par", "PARSFILE\nSPEED_TARGET_CONSTANT 60\nEND\n");
    bool rejected_stale_run = false;
    try { syncCarSimBrowserResult(simfile, archive); }
    catch (const std::runtime_error&) { rejected_stale_run = true; }
    require(rejected_stale_run && read(gui / "LastRun.vs") == "new header",
            "Changed CarSim source must not publish stale output");
    const std::string original_path =
        "PARSFILE\nset_description path_id Straight East\nSPEED_TARGET_CONSTANT 40\n"
        "LTARG_TABLE SPLINE_FLAT\n0, 0\n1, 1\n2, 0\nENDTABLE\nEXPORT Yaw\nPORTS_EXP 1,20\nEND\n";
    write(gui / "Run_all.par", original_path);
    const auto staged = root / "staged_run";
    stageCarSimSimfile(simfile, staged);
    const auto solver = DoubleLaneChange::fromCarSimParsfile(staged / "Run_all.par");
    const auto visualizer = DoubleLaneChange::fromCarSimParsfile(staged / "Run_visualizer.par");
    require(solver.at(1).y == 1.0 && visualizer.at(1).y == 1.0 &&
            read(staged / "Run_all.par").find("SPEED_TARGET_CONSTANT 40") != std::string::npos &&
            read(staged / "Run_all.par") == original_path &&
            read(staged / "simfile.sim").find("PORTS_EXP 1,20") != std::string::npos &&
            read(staged / "Run_visualizer.par") == original_path &&
            read(gui / "Run_all.par") == original_path,
            "Both run copies must preserve the native reference");
    require(std::filesystem::equivalent(root.parent_path(), temp),
            "Unexpected Browser sync test directory");
    std::filesystem::remove_all(root);
    std::cout << "PASS: CarSim Browser sync archives cache and rejects changed source\n";
}
void testCarSimIo() {
    const auto dir = std::filesystem::temp_directory_path() /
        ("mpc_carsim_io_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    const auto writeImports = [&](const char* mode, const char* unit) {
        std::ofstream out(dir / "LastRun_echo.par");
        out << "IMPORT IMP_STEER_L1 " << mode << " 0 ; " << unit << " ! left\n"
            << "IMPORT IMP_STEER_R1 REPLACE 0 ; deg\n"
               "IMPORT IMP_OTHER REPLACE 7 ; N\n";
    };
    CarSimConfig config;
    config.steering_right_index = 1;
    writeImports("REPLACE", "deg");
    require(readCarSimImports(dir, config, 3) == std::vector<double>({0.0, 0.0, 7.0}),
            "CarSim uncontrolled imports must retain their declared initial values");
    for (int bad_case = 0; bad_case < 4; ++bad_case) {
        auto bad = config;
        writeImports(bad_case == 0 ? "ADD" : "REPLACE", bad_case == 1 ? "rad" : "deg");
        if (bad_case == 2) std::swap(bad.steering_left_index, bad.steering_right_index);
        bool rejected = false;
        try { (void)readCarSimImports(dir, bad, bad_case == 3 ? 4 : 3); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "Invalid CarSim steering mode, units, indices or count was accepted");
    }
#ifdef TEST_CARSIM_DLL
    writeImports("REPLACE", "deg");
    config.solver_dll = TEST_CARSIM_DLL;
    config.simfile = dir / "fixture.sim";
    for (int count : {2, 20, 23, 0}) {
        writeImports("REPLACE", "deg");
        if (count >= 20) {
            std::ofstream out(dir / "LastRun_echo.par", std::ios::app);
            out << "EXPORT AX 0\nEXPORT AY 0\nEXPORT BETA 0\nEXPORT RHO_ROAD 0\n";
        }
        { std::ofstream out(config.simfile); out << count; }
        CarSimPlant plant(config);
        auto state = plant.initialState();
        require(state.x == 5.0 && state.y == 10.0 && state.vx == 20.0 &&
                state.psi == 0.03 && state.steer_front_left == 0.1 && state.steer_front_right == -0.2,
                "CarSim feedback must bind SI variables independently of export count and order");
        require(count >= 20
                ? state.body_ax == 1.25 && state.body_ay == -2.5 &&
                  state.measured_beta == 0.02 && state.driver_curvature == 0.003
                : std::isnan(state.body_ax) && std::isnan(state.body_ay) &&
                  std::isnan(state.measured_beta) && std::isnan(state.driver_curvature),
                "Exported telemetry must stay in SI and legacy missing channels must stay unavailable");
        require(std::abs(plant.step(state, 0.02, 0.04) - 0.04) < 1e-12 &&
                std::abs(state.x - 5.28) < 1e-10 &&
                std::abs(state.steer_front_left - 0.02) < 1e-12 &&
                std::abs(state.steer_front_right - 0.02) < 1e-12,
                "CarSim substeps lost the steering conversion or uncontrolled import initial value");
    }
#endif
    std::filesystem::remove_all(dir);
    std::cout << "PASS: CarSim variable export layout and steering IMPORT contract\n";
}

void testCarSimRackSteeringLimit() {
    const auto dir = std::filesystem::temp_directory_path() / "mpc_carsim_rack_fixture";
    std::filesystem::create_directories(dir);
    {
        std::ofstream echo(dir / "LastRun_echo.par");
        echo << "OPT_STEER_DEF 1\nOPT_RACK(1) 1\n"
                "RACK_KIN_TABLE(1,1) SPLINE\n-75, -30\n0, 0\n75, 42\nENDTABLE\n"
                "RACK_KIN_TABLE(1,2) SPLINE\n-75, -42\n0, 0\n75, 30\nENDTABLE\n"
                "RACK_KIN_GAIN(1,2) 0.8\nRACK_KIN_OFFSET(1,2) 1\n"
                "IMPORT IMP_STEER_L1 REPLACE 0 ; deg ! #1\n"
                "IMPORT IMP_STEER_R1 REPLACE 0 ; deg ! #2\n";
    }
    CarSimConfig config;
    config.steering_right_index = 1;
    require(std::abs(readCarSimSteeringModel(dir, config).max_front_angle * config.steering_gain - 25.0) < 1e-9,
            "CarSim rack range did not account for both wheels and table modifiers");
    std::swap(config.steering_left_index, config.steering_right_index);
    bool rejected = false;
    try { (void)readCarSimSteeringModel(dir, config); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "Automatic CarSim steering limit accepted mismatched imports");
    config.steering_left_index = 0;
    config.steering_right_index = -1;
    config.steering_wheel_input = true;
    const auto writeHandwheel = [&](double rack_pitch) {
        std::ofstream echo(dir / "LastRun_echo.par");
        echo << "OPT_STEER_DEF 1\nOPT_RACK(1) 1\nOPT_STR_BY_TRQ 0\nOPT_STEER_EXT(1) 0\n"
                "RACK_KIN_TABLE(1,1) SPLINE\n-60, -30\n0, 0\n60, 30\nENDTABLE\n"
                "RACK_KIN_TABLE(1,2) SPLINE\n-50, -25\n0, 0\n50, 25\nENDTABLE\n"
                "SET_UNITS_TABLE_ROW RACK_TRAVEL_TABLE(1) rev\n"
                "RACK_TRAVEL_COEFFICIENT(1) " << rack_pitch << "\n"
                "IMPORT IMP_STEER_SW REPLACE 0 ; deg ! #1\n";
    };
    writeHandwheel(40);
    const auto slower = readCarSimSteeringModel(dir, config);
    writeHandwheel(50);
    const auto faster = readCarSimSteeringModel(dir, config);
    const double front = 10.0 / config.steering_gain;
    require(std::abs(slower.inputAngle(front) * config.steering_gain - 180.0) < 1e-9 &&
            std::abs(faster.inputAngle(front) * config.steering_gain - 144.0) < 1e-9 &&
            std::abs(faster.max_front_angle * config.steering_gain - 25.0) < 1e-9,
            "Handwheel conversion did not follow the CarSim rack pitch or shared rack travel");
    {
        std::ofstream echo(dir / "LastRun_echo.par", std::ios::app);
        echo << "RACK_TRAVEL_TABLE(1) LINEAR\n-2, -60\n0, 0\n1, 50\nENDTABLE\n";
    }
    const auto nonlinear = readCarSimSteeringModel(dir, config);
    require(std::abs(nonlinear.inputAngle(-front) * config.steering_gain + 240.0) < 1e-9,
            "Handwheel conversion did not invert the nonlinear rack travel table");
    std::filesystem::remove(dir / "LastRun_echo.par");
    std::filesystem::remove(dir);
}

void testCarSimMpcModel() {
    const auto root = std::filesystem::temp_directory_path() /
        ("mpc_carsim_model_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(root);
    const auto echo = root / "LastRun_echo.par";
    {
        std::ofstream out(echo, std::ios::binary);
        out << "! M_TL 1501 ; kg\n! IZZ_TL 2192.089539 ; kg-m2\n"
               "! LX_CG_TL 1049.562958 ; mm\nLX_AXLE(1) 0 ; mm\n"
               "LX_AXLE(2) 2910 ; mm\nMU_ROAD_CONSTANT(1) 0.8\n"
               "MU_ROAD_GAIN(1) 1\nMU_ROAD_OFFSET(1) 0\n"
               "MU_ROAD_COMBINE(1) ADD\nMU_ROAD_L_CONSTANT(1) 0\n"
               "SPEED_TARGET_CONSTANT(1) 45 ; km/h\n";
        for (int axle = 1; axle <= 2; ++axle)
            for (int side = 1; side <= 2; ++side) {
                const auto suffix = "(" + std::to_string(axle) + "," +
                                    std::to_string(side) + ")";
                out << "FY_TIRE_CARPET" << suffix << " 2D_FROM_ZERO\n"
                       "0, 1000, 5000, 9000\n0.5, 100, 500, 900\n"
                       "1, 200, 1000, 1800\nENDTABLE\n";
                out << "FY_TIRE_GAIN" << suffix << " 1\n"
                    << "FY_TIRE_OFFSET" << suffix << " 0\n"
                    << "ALPHA_START_FY_TIRE" << suffix << " 0\n"
                    << "ALPHA_SCALE_FY_TIRE" << suffix << " 1\n"
                    << "FZ_START_FY_TIRE" << suffix << " 0\n"
                    << "FZ_SCALE_FY_TIRE" << suffix << " 1\n"
                    << "MU_REF_Y" << suffix << " 1\n";
            }
    }
    const auto model = readCarSimMpcModel(root);
    TireTable exported_tire(model.tire_csv);
    require(exported_tire.minLoad() == 0.0,
            "CarSim 2D_FROM_ZERO hidden zero-load column was not reconstructed");
    require(model.vehicle.mass == 1501 &&
            std::abs(model.vehicle.iz - 2192.089539) < 1e-8 &&
            std::abs(model.vehicle.a - 1.049562958) < 1e-9 &&
            std::abs(model.vehicle.b - 1.860437042) < 1e-9 &&
            model.vehicle.road_grip_scale == 0.8 &&
            model.front_stiffness_n_per_rad > 0 &&
            model.rear_stiffness_n_per_rad > 0 &&
            model.speed_target_kmh == "45", "CarSim MPC model values are incorrect");
    {
        std::ifstream in(echo, std::ios::binary);
        std::string content{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        const auto pos = content.find("MU_ROAD_CONSTANT(1) 0.8");
        require(pos != std::string::npos, "Constant grip fixture missing");
        content.replace(pos, std::string("MU_ROAD_CONSTANT(1) 0.8").size(),
            "MU_ROAD_TABLE(1) STEP\n0, 0.9\n100, 0.6\n200, 0.8\nENDTABLE\n"
            "SSTART_MU_ROAD(1) 10\nSSCALE_MU_ROAD(1) 2\nROAD_PATH_ID(1) 1\nPATH_ID_DM 1");
        std::ofstream out(echo, std::ios::binary | std::ios::trunc); out << content;
    }
    const auto variable = readCarSimMpcModel(root);
    require(variable.road_grip.variable() && variable.road_grip.at(0) == 0.9 &&
            variable.road_grip.at(209.99) == 0.9 && variable.road_grip.at(210) == 0.6 &&
            variable.road_grip.at(410) == 0.8,
            "CarSim STEP road grip or station scaling incorrect");
    const auto stop_file=root / "private_stop.par";
    { std::ofstream out(stop_file); out << "OPT_STOP 1\nSSTOP 180\nTSTOP 20\n"; }
    extendCarSimStationStop(stop_file,180.0);
    { std::ifstream in(stop_file); const std::string content{std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
      require(content.find("SSTOP 190")!=std::string::npos && content.find("OPT_STOP 1")!=std::string::npos,
              "Staged CarSim station limit was not extended"); }
    { std::ofstream out(stop_file); out << "OPT_STOP 0\nSSTOP = SSTART + 1 ;\n"; }
    extendCarSimStationStop(stop_file,180.0);
    { std::ifstream in(stop_file); const std::string content{std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
      require(content.find("SSTOP = SSTART + 1")!=std::string::npos,
              "Inactive CarSim stop expression changed"); }
    std::filesystem::remove_all(root);
    std::cout << "PASS: CarSim solver echo supplies the MPC vehicle and tire model\n";
}
void testRlModule() {
    const auto weights3 = loadConfig(std::string(PROJECT_SOURCE_DIR) + "/configs/strong_weights3.ini");
    const auto full4 = loadConfig(std::string(PROJECT_SOURCE_DIR) + "/configs/strong_full4.ini");
    require(weights3.rl.policy_action_names == "q_y, q_psi, r_delta" &&
            full4.rl.max_np_change_per_decision == 2,
            "Mainline weight actions and bounded full horizon profile must remain distinct");
    auto limited = neutralRlAction(full4.rl);
    for (int i = 0; i < 20; ++i) {
        const auto prior = limited;
        const double request = i % 2 ? -1.0 : 1.0;
        limited = advanceRlTuning({request, request, request, request}, prior, full4.rl);
        require(std::abs(limited.np - prior.np) <= 2 && limited.np >= full4.mpc.nc &&
                limited.np >= full4.rl.min_np && limited.np <= full4.rl.max_np &&
                limited.q_y / prior.q_y <= 1.08 + 1e-12 && prior.q_y / limited.q_y <= 1.08 + 1e-12,
                "Full4 tuning must respect integer horizon and weight slew bounds");
    }
    for (const auto& item : {std::pair<const char*, int>{"strong_qy_only.ini", 1}, {"strong_qy_qpsi.ini", 2}}) {
        const auto named = loadConfig(std::string(TEST_LEGACY_CONFIG_DIR) + "/" + item.first);
        const auto a = neutralRlAction(named.rl);
        require(named.rl.policy_action_dims == item.second && !named.rl.policy_action_names.empty() &&
                a.np == 36 && a.q_y == 18400 && a.q_psi == 8960 && a.r_delta == 10800,
                "Named fixed-Np policies must retain strong-MPC neutral parameters");
        require(configToIni(named).find("policy_action_names = ") != std::string::npos,
                "Effective config must retain named action metadata");
    }
    const auto reward_base = loadConfig(std::string(TEST_LEGACY_CONFIG_DIR) + "/strong_actions3.ini");
    for (int wy : {2, 4}) {
        const auto variant = loadConfig(std::string(TEST_LEGACY_CONFIG_DIR) +
            "/strong_actions3_wy" + std::to_string(wy) + ".ini");
        const auto a = neutralRlAction(variant.rl);
        const double base_reward = scalarizedRlReward(.1, .02, .01, 36,
            reward_base.mpc, reward_base.rl, 0, 36, a, a);
        const double variant_reward = scalarizedRlReward(.1, .02, .01, 36,
            variant.mpc, variant.rl, 0, 36, a, a);
        require(std::abs(variant_reward - base_reward +
            variant.rl.reward.reward_scale * (wy - 1) * .25) < 1e-12,
            "Reward ablation must change only the weighted lateral quadratic loss");
    }
    for (int dims : {2, 3, 4}) {
        const auto strong = loadConfig(std::string(TEST_LEGACY_CONFIG_DIR) +
            "/strong_actions" + std::to_string(dims) + ".ini");
        const auto zero = neutralRlAction(strong.rl);
        require(zero.np == 36 && zero.q_y == 18400 && zero.q_psi == 8960 &&
                zero.r_delta == 10800 && strong.mpc.nc == 13 &&
                strong.rl.policy_action_dims == dims,
                "Strong policy neutral action must match verified strong MPC");
    }
    auto config = loadConfig(std::string(TEST_LEGACY_CONFIG_DIR) + "/carsim_python_rl.ini");
    require(!config.stop_at_reference_end && config.distance_m == 120.0 &&
            config.rl.reward.tracking_v2,
            "Training must use the shared 120 m endpoint and current reward");
    const auto neutral = neutralRlAction(config.rl);
    const auto joint_file = loadConfig(std::string(TEST_LEGACY_CONFIG_DIR) + "/carsim_python_rl_joint.ini");
    require(joint_file.rl.reward.mode == "joint_tracking" &&
            joint_file.rl.weight_action_mode == "continuous_weights" &&
            joint_file.rl.observation_profile == "road_preview_joint" &&
            joint_file.mpc.q_y == config.mpc.q_y,
            "Joint experiment must preserve the fixed MPC and use a distinct policy signature");
    auto continuous = config.rl;
    continuous.weight_action_mode = "continuous_weights";
    const auto zero = advanceRlTuning({0, 0, 0, 0}, neutral, continuous);
    require(zero.np == neutral.np && std::abs(zero.q_y - neutral.q_y) < 1e-9 &&
            std::abs(zero.q_psi - neutral.q_psi) < 1e-9 &&
            std::abs(zero.r_delta - neutral.r_delta) < 1e-9,
            "Continuous zero action must match fixed MPC");
    const auto small = advanceRlTuning({0, 0.01, 0, 0}, neutral, continuous);
    const auto larger = advanceRlTuning({0, 0.02, 0, 0}, neutral, continuous);
    require(neutral.q_y < small.q_y && small.q_y < larger.q_y,
            "Continuous Qy action must preserve small changes");
    auto joint = config.rl;
    joint.reward.mode = "joint_tracking";
    joint.reward.w_course = 0;
    joint.reward.w_sideslip = 0;
    const auto joint_reward = [&](double heading, double sideslip) {
        return scalarizedRlReward(0.1, heading, 0, neutral.np, config.mpc,
                                  joint, 0, neutral.np, neutral, neutral, 0, 0, sideslip);
    };
    require(joint_reward(0, 0) > joint_reward(0.035, 0) &&
            joint_reward(0.035, 0) == joint_reward(0.035, 0.01) &&
            std::abs(joint_reward(3.141592653589793 - 0.01, 0) -
                     joint_reward(-3.141592653589793 + 0.01, 0)) < 1e-9,
            "Joint reward must distinguish heading, ignore beta when course is disabled, and wrap angles");
    const auto joint_changed = advanceRlTuning({0, 1, 1, 1}, neutral, joint);
    const auto terms = jointRewardTerms(0.1, 0.02, 0.01, neutral.np + 1,
        config.mpc, joint, 0.0, neutral.np, joint_changed, neutral,
        0.2, 0.01, 0.0, 0.5);
    const double total_reward = scalarizedRlReward(0.1, 0.02, 0.01,
        neutral.np + 1, config.mpc, joint, 0.0, neutral.np,
        joint_changed, neutral, 0.2, 0.01, 0.0, 0.5);
    require(terms.growth > 0 && terms.parameter_switch > 0 &&
            std::abs(total_reward + joint.reward.reward_scale * terms.total()) < 1e-10,
            "Joint reward components must include growth and switching and sum to scalar reward");
    auto narrow = joint;
    narrow.min_np = neutral.np - 2;
    narrow.max_np = neutral.np + 2;
    const auto switching = [&](const RlConfig& settings) {
        return jointRewardTerms(0, 0, 0, neutral.np + 2, config.mpc, settings, 0, neutral.np,
                                neutral, neutral, 0, 0, 0, 0).parameter_switch;
    };
    const double relative_switch = switching(narrow);
    narrow.reward.np_change_scale_steps = 16;
    require(std::abs(relative_switch - 16 * switching(narrow)) < 1e-14,
            "Fixed Np reward scale must be independent of a four-step action range");
    narrow.max_np += 12;
    require(std::abs(relative_switch - 16 * switching(narrow)) < 1e-14,
            "Expanding the range must leave the fixed-scale switching term unchanged");
    auto wave = joint;
    wave.reward.mode = "joint_tracking_wave_balance";
    wave.reward.wave_bounds = {20, 60, 80};
    wave.reward.wave_rmse_refs = {0.2, 0.2};
    wave.reward.wave_peak_refs = {0.3, 0.3};
    wave.reward.w_wave_tracking = 0.25;
    wave.reward.w_wave_peak = 0.5;
    const auto wave_terms = [&](double ey, double x) {
        return jointRewardTerms(ey, 0.02, 0, neutral.np, config.mpc, wave,
                                0, neutral.np, neutral, neutral, 0, 0, 0, 0, x);
    };
    require(wave_terms(0.24, 19.99).wave_tracking == 0 &&
            wave_terms(0.24, 80.01).wave_peak == 0 &&
            std::abs(wave_terms(0.24, 60).wave_tracking-2*wave_terms(0.24, 59.99).wave_tracking)<1e-12 &&
            wave_terms(0.24, 60).wave_peak > wave_terms(0.22, 60).wave_peak &&
            wave_terms(0.24, 60).heading == wave_terms(0.24, 19.99).heading &&
            wave_terms(2.0, 60).wave_tracking > wave_terms(1.0, 60).wave_tracking,
            "Wave loss must own the divider in wave two and preserve old heading terms");
    const auto historical = wave_terms(0.24, 60);
    wave.reward.mode = "joint_tracking_wave_balance_v2";
    require(std::abs(wave_terms(0.24, 60).total() - historical.total()) < 1e-12,
            "Version 2 must preserve the wave formula for identical references");
    wave.reward.wave_rmse_refs[1] *= 2;
    require(wave_terms(0.24, 60).wave_tracking < historical.wave_tracking &&
            wave_terms(0.24, 60).heading == historical.heading,
            "Version 2 references must only change the intended segment term");
    require(neutral.np == config.mpc.np &&
            std::abs(neutral.q_y - config.mpc.q_y) < 1e-12 &&
            std::abs(neutral.q_psi - config.mpc.q_psi) < 1e-12 &&
            std::abs(neutral.r_delta - config.mpc.r_delta) < 1e-12,
            "Neutral action must match the fixed MPC parameters");
    const std::array<double, 4> high{1, 1, 1, 1}, low{-1, -1, -1, -1};
    const auto raised = advanceRlTuning(high, neutral, config.rl);
    const auto lowered = advanceRlTuning(low, raised, config.rl);
    require(raised.np == config.rl.max_np && lowered.np == config.rl.min_np &&
            raised.q_y == config.rl.maxWeight(0) && raised.q_psi == config.rl.maxWeight(1) &&
            raised.r_delta == config.rl.maxWeight(5) && lowered.q_y == config.rl.minWeight(0) &&
            lowered.q_psi == config.rl.minWeight(1) && lowered.r_delta == config.rl.minWeight(5),
            "Default discrete actions must reach horizon and weight endpoints in one decision");
    const auto& discrete = config.rl;
    require(discrete.min_np >= config.mpc.nc && discrete.max_np > neutral.np && discrete.np_step == 1 &&
            discrete.decision_steps == 2,
            "The 40 ms MPC must expose feasible integer horizons at 80 ms policy intervals");
    for (int np = discrete.min_np; np <= discrete.max_np; np += discrete.np_step) {
        const int span = np < neutral.np ? neutral.np - discrete.min_np : discrete.max_np - neutral.np;
        const double request = static_cast<double>(np - neutral.np) / span;
        require(advanceRlTuning({request, 0, 0, 0}, neutral, discrete).np == np,
                "Every configured horizon must be reachable");
    }
    const auto intermediate = advanceRlTuning({0, -0.5, 0.35, 0.67}, neutral, discrete);
    require(intermediate.q_y == discrete.weight_choices[0].at(1) &&
            intermediate.q_psi == discrete.weight_choices[1].at(3) &&
            intermediate.r_delta == discrete.weight_choices[5].at(3),
            "Interior requests must select exact array entries");
    const auto candidates = discrete.weight_choices[0].size();
    for (std::size_t i = 0; i < candidates; ++i) {
        const double request = -1.0 + 2.0 * static_cast<double>(i) / (candidates - 1);
        const auto action = advanceRlTuning({0, request, request, request}, neutral, discrete);
        require(action.q_y == discrete.weight_choices[0].at(i) &&
                action.q_psi == discrete.weight_choices[1].at(i) &&
                action.r_delta == discrete.weight_choices[5].at(i),
                "Every candidate per learned weight must be reachable");
    }
    const auto saved = configToIni(config);
    require(saved.find("np_step = 1") != std::string::npos &&
            saved.find("q_y_values = ") != std::string::npos &&
            saved.find("q_psi_values = ") != std::string::npos && saved.find("r_delta_values = ") != std::string::npos,
            "Effective configuration must retain the discrete action space");
    RlConfig legacy;
    legacy.smooth_tuning = true;
    const auto legacy_neutral = neutralRlAction(legacy);
    const auto legacy_raised = advanceRlTuning(high, legacy_neutral, legacy);
    require(legacy_raised.q_y > legacy_neutral.q_y &&
            legacy_raised.q_y / legacy_neutral.q_y <= legacy.max_weight_ratio_per_decision + 1e-12 &&
            legacy_raised.q_y < legacy.maxWeight(0),
            "Archived continuous actions must retain weight smoothing");
    auto base = config.mpc;
    base.q_vy = 0.37;
    base.q_r = 7.5;
    base.r_steer = 9.0;
    const auto tuned = applyRlAction(base, neutral, config.rl);
    require(tuned.np == config.rl.nominal_np && tuned.q_vy == base.q_vy &&
            tuned.q_r == base.q_r && tuned.q_tire_slip == base.q_tire_slip &&
            tuned.r_steer == base.r_steer,
            "Untrained MPC weights changed by a Python action");
    const auto reference = testReference();
    VehicleState state;
    state.vx = 60.0 / 3.6;
    state.measured_beta = 0.02;
    require(vehicleSideslip(state) == 0.02,
            "Available CarSim Beta must feed the observed vehicle sideslip");
    state.measured_beta = std::numeric_limits<double>::quiet_NaN();
    require(vehicleSideslip(state) == std::atan2(state.vy, state.vx),
            "Legacy cases without Beta must compute sideslip from body velocity");
    require(RlConfig{}.observation_profile == "road_preview_v2" &&
            config.rl.observation_profile == "road_preview_v2",
            "New training must use the road preview profile");
    require(roadPreviewDistance(config.rl, config.mpc.dt, 0.0) == 0.0 &&
            roadPreviewDistance(config.rl, config.mpc.dt, 2.0) == 10.0 &&
            roadPreviewDistance(config.rl, config.mpc.dt, 10.0) == 20.0 &&
            roadPreviewDistance(config.rl, config.mpc.dt, 20.0) == 40.0 &&
            roadPreviewDistance(config.rl, config.mpc.dt, 30.0) == 50.0,
            "Road preview must scale with speed between the configured distance bounds");
    auto preview_config = config.rl;
    preview_config.min_np = 10;
    preview_config.max_np = 80;
    preview_config.np_step = preview_config.max_np_change_per_decision = 2;
    preview_config.decision_steps = 4;
    preview_config.curvature_preview_s = 1.5;
    preview_config.road_preview_min_m = preview_config.road_preview_max_m = 0.0;
    require(std::abs(roadPreviewDuration(preview_config, 0.02) - 3.18) < 1e-12,
            "Preview must cover the horizon slew, decision latency and margin");
    state.x = 40.0;
    const auto dry = [](double) { return 1.5; };
    const auto grip_drop = [](double x) { return x < 55.0 ? 1.5 : 0.03; };
    const auto dry_obs = makeRoadPreviewObservation(state, reference, dry,
        config.distance_m, config.mpc, preview_config, neutral.np, 0.0);
    const auto drop_obs = makeRoadPreviewObservation(state, reference, grip_drop,
        config.distance_m, config.mpc, preview_config, neutral.np, 0.0);
    require(drop_obs.size() == 14 && std::all_of(drop_obs.begin(), drop_obs.end(),
                [](double x) { return std::isfinite(x); }) &&
            drop_obs[5] == dry_obs[5] && drop_obs[6] > dry_obs[6] &&
            drop_obs[7] > 0.0 && drop_obs[7] < dry_obs[7] &&
            drop_obs[12] < dry_obs[12] && drop_obs[13] == dry_obs[13],
            "Distant grip loss must reach the preview without affecting immediate demand");
    preview_config.observation_profile = "road_preview_joint";
    const auto joint_obs = makeRoadPreviewObservation(state, reference, dry,
        config.distance_m, config.mpc, preview_config, neutral.np, 0.0, &neutral);
    require(joint_obs.size() == 20 && std::all_of(joint_obs.begin(), joint_obs.end(),
                [](double x) { return std::isfinite(x); }),
            "Joint preview must have 20 finite inputs");
    preview_config.observation_profile = "road_preview_phase_v1";
    preview_config.reward.wave_bounds = {20.,60.,85.};
    state.body_ay = 2.;
    const auto phase_obs = makeRoadPreviewObservation(state, reference, dry, config.distance_m,
        config.mpc, preview_config, neutral.np, 0., &neutral);
    require(phase_obs.size() == 26 && std::equal(joint_obs.begin(),joint_obs.end(),phase_obs.begin()) &&
            std::all_of(phase_obs.begin()+20,phase_obs.end(),[](double x) { return std::isfinite(x); }) &&
            phase_obs[22] == .5 && phase_obs[23] == 0.,
            "Phase preview retains all 20 preceding inputs and uses current station only");
    RlConfig wave_config;
    wave_config.decision_steps = 2;
    wave_config.reward.wave_bounds = {0.,2.,4.};
    wave_config.reward.wave_mae_refs = wave_config.reward.wave_peak_refs = wave_config.reward.wave_rmse_refs = {1.,1.};
    wave_config.reward.wave_constraint_weights = {.25,.30,.10};
    wave_config.reward.mode = "joint_tracking_wave_balance_v4";
    PhaseRewardProgress constrained, original;
    auto original_config = wave_config;
    original_config.reward.mode = "joint_tracking_wave_balance_v3";
    double undiscounted_penalty = 0.;
    for (int i=0; i<4; ++i) {
        JointRewardTerms old_terms, new_terms;
        const double ey = i<2 ? .5 : 2.;
        original.update(old_terms,original_config,i,i+1,ey,0.,0.,i/2);
        constrained.update(new_terms,wave_config,i,i+1,ey,0.,0.,i/2);
        require(std::abs(new_terms.total()-new_terms.wave_constraint-old_terms.total())<1e-12 &&
                (i<2 ? new_terms.wave_constraint==0. : new_terms.wave_constraint>0.),
                "Wave constraint charges only realized exceedance without changing the v3 terms");
        undiscounted_penalty += new_terms.wave_constraint*std::pow(wave_config.discount_gamma,i/2)/40.;
    }
    require(std::abs(undiscounted_penalty-.65)<1e-12,
            "The second wave has independent peak, MAE and RMSE charges with no duplicate peak");
    preview_config.observation_profile = "road_preview";
    require(makeRoadPreviewObservation(state, reference, dry, config.distance_m,
                config.mpc, preview_config, neutral.np, 0.0).size() == 12,
            "Archived road preview policies must retain their 12 inputs");
    const double reward = scalarizedRlReward(0.1, 0.02, 0.01, neutral.np,
        config.mpc, config.rl, 0.0, neutral.np, neutral, neutral);
    require(std::isfinite(reward) && reward < 0.0, "C++ reward is invalid");
    const double accurate = scalarizedRlReward(0.0, 0.0, 0.0, neutral.np,
        config.mpc, config.rl, 0.0, neutral.np, neutral, neutral);
    require(std::abs(accurate) < 1e-12, "Zero-loss reward must be zero");
    const double moderate = scalarizedRlReward(0.05, 0.0, 0.0, neutral.np,
        config.mpc, config.rl, 0.0, neutral.np, neutral, neutral);
    const double at_threshold = scalarizedRlReward(0.25, 0.0, 0.0, neutral.np,
        config.mpc, config.rl, 0.0, neutral.np, neutral, neutral);
    const double large = scalarizedRlReward(0.35, 0.0, 0.0, neutral.np,
        config.mpc, config.rl, 0.0, neutral.np, neutral, neutral);
    require(accurate > moderate && moderate > at_threshold && at_threshold > large &&
            std::abs(at_threshold / moderate - 25.0) < 1e-12 && large / moderate > 49.0,
            "Lateral reward must be quadratic with extra loss above 0.25 m");
    const auto lateral_reward = [&](double ey, double rate) {
        return scalarizedRlReward(ey, 0, 0, neutral.np, config.mpc, config.rl,
            0, neutral.np, neutral, neutral, 0, 0, 0, rate);
    };
    require(lateral_reward(0.05, -0.2) == moderate &&
            lateral_reward(0.05, -0.8) < moderate &&
            lateral_reward(0.05, 0.8) == lateral_reward(-0.05, -0.8),
            "Lateral reward must penalize fast crossing and treat left/right growth equally");
    const auto& r = config.rl.reward;
    const double rate_loss = scalarizedRlReward(0.0, 0.0, 0.0, neutral.np,
        config.mpc, config.rl, -r.steer_rate_scale_rad_s * config.mpc.dt,
        neutral.np, neutral, neutral);
    require(std::abs(rate_loss + r.reward_scale * r.w_steer_rate) < 1e-12,
            "Rate loss must stay active without a steering slew limit");
    const double spike_loss = scalarizedRlReward(0.0, 0.0, 0.0, neutral.np,
        config.mpc, config.rl, -3.0 * r.steer_rate_scale_rad_s * config.mpc.dt,
        neutral.np, neutral, neutral);
    require(std::abs(spike_loss + 8.0 * r.reward_scale * r.w_steer_rate) < 1e-12,
            "Steering rate spikes must still incur additional loss above twice the scale");
    const double beta = 2.0 * r.sideslip_threshold_rad;
    const double sideslip_loss = scalarizedRlReward(0.0, -beta, 0.0, neutral.np,
        config.mpc, config.rl, 0.0, neutral.np, neutral, neutral, 0.0, 0.0, beta);
    require(std::abs(sideslip_loss + r.reward_scale * r.w_sideslip) < 1e-12,
            "Matching course must leave only the excess sideslip loss");
    require(rlDecisionReward(-4.0 * r.reward_scale, 4, 1, false, false, config.rl) ==
                -1.0 - r.qp_failure_penalty &&
            rlDecisionReward(-r.reward_scale, 1, 1, false, false, config.rl) ==
                -1.0 - r.qp_failure_penalty &&
            rlDecisionReward(-r.reward_scale, 2, 0, true, true, config.rl) ==
                -1.0 - r.failure_penalty &&
            rlDecisionReward(-r.reward_scale, 1, 0, false, true, config.rl) ==
                -1.0 - r.incomplete_episode_penalty,
            "Event penalties must be independent of decision length");
    std::cout << "PASS: Python bridge observation, action and reward contracts\n";
}

void testMpcConstraints() {
    const auto ref = testReference();
    auto config = loadConfig(std::string(PROJECT_SOURCE_DIR) + "/configs/default.ini");
    TireTable tires(std::string(PROJECT_SOURCE_DIR) + "/configs/magic_tire.csv");
    auto model = config.vehicle;
    model.vx = 12.5;
    model.mass = 1501;
    model.iz = 2192.089539;
    model.a = 1.049562958;
    model.b = 1.860437042;
    model.road_grip_scale = 0.8;
    VehicleState operating;
    operating.vx=model.vx;
    operating.vy=0.4;
    operating.psi=0.12;
    operating.r=0.15;
    operating.x=10.0;
    operating.y=1.0;
    constexpr double steer=0.07, ax=0.2, epsilon=1e-4, small_dt=1e-5;
    const auto [front_load,rear_load]=staticWheelLoads(model);
    const double alpha_f=steer-(operating.vy+model.a*operating.r)/operating.vx;
    const double cf=2.0*model.road_grip_scale*
        (tires.lateralForce(alpha_f+1e-5,front_load)-tires.lateralForce(alpha_f-1e-5,front_load))/(2e-5);
    const double fyf0=2.0*model.road_grip_scale*tires.lateralForce(alpha_f,front_load);
    const double fx_over_m=ax-operating.vy*operating.r+fyf0*steer/model.mass;
    const auto body_derivative=[&](const VehicleState& s) {
        const double fyf=2.0*model.road_grip_scale*
            tires.lateralForce(steer-(s.vy+model.a*s.r)/s.vx,front_load);
        const double fyr=2.0*model.road_grip_scale*
            tires.lateralForce((model.b*s.r-s.vy)/s.vx,rear_load);
        return PredictionState{(fyf+fyr)/model.mass-s.vx*s.r,
            s.vy*s.r+fx_over_m-fyf*steer/model.mass,
            s.r,(model.a*fyf-model.b*fyr)/model.iz,
            s.vx*std::sin(s.psi)+s.vy*std::cos(s.psi),
            s.vx*std::cos(s.psi)-s.vy*std::sin(s.psi)};
    };
    const auto linear=discretizeErrorModel(model,tires,operating,steer,ax,small_dt);
    const PredictionState working_state{operating.vy,operating.vx,operating.psi,
        operating.r,operating.y,operating.x};
    const auto predicted=matrixTimesState(linear.a,working_state);
    const auto actual_derivative=body_derivative(operating);
    {
        auto tire_state = operating;
        tire_state.alpha_front = 0.015;
        tire_state.alpha_rear = -0.005;
        constexpr double front_force_bias = 200.0;
        constexpr double rear_force_bias = -60.0;
        const auto dynamic = discretizeErrorModel(model, tires, tire_state, steer, ax, small_dt,
            0.15, 0.40, 0.30, front_force_bias, rear_force_bias);
        auto x = working_state;
        x[6] = tire_state.alpha_front;
        x[7] = tire_state.alpha_rear;
        auto next = matrixTimesState(dynamic.a, x);
        for (int i = 0; i < prediction_state_count; ++i)
            next[i] += dynamic.b[i] * steer + dynamic.c[i];
        const double mu = model.road_grip_scale;
        const double front_force = 2 * mu * tires.lateralForce(x[6] / mu, front_load) +
                                   front_force_bias;
        const double rear_force = 2 * mu * tires.lateralForce(x[7] / mu, rear_load) +
                                  rear_force_bias;
        const double yaw_accel = (model.a * front_force * std::cos(steer) -
                                  model.b * rear_force) / model.iz;
        const double yaw_steer_derivative = -model.a * front_force * std::sin(steer) / model.iz;
        constexpr double jacobian_dt = 1e-7;
        const auto derivative = discretizeErrorModel(model, tires, tire_state, steer, ax, jacobian_dt,
            0.15, 0.40, 0.30, front_force_bias, rear_force_bias);
        require(std::abs(derivative.b[3] / jacobian_dt - yaw_steer_derivative) < 0.01 &&
                std::abs(next[3] - x[3] - small_dt * yaw_accel) < 1e-7 &&
                next[6] > x[6] && next[7] < x[7] && dynamic.b[6] > 0.0,
                "Dynamic tire prediction must start at measured slip and relax toward instantaneous slip");
    }
    const double slip_f=steer-(operating.vy+model.a*operating.r)/operating.vx;
    const double slip_r=(model.b*operating.r-operating.vy)/operating.vx;
    require(std::abs(tires.lateralForce(slip_f,front_load) +
                     tires.lateralForce(-slip_f,front_load)) < 1e-8,
            "Nonlinear tire force must be odd in slip");
    const double fyf_nl=2.0*model.road_grip_scale*tires.lateralForce(slip_f,front_load);
    const double fyr_nl=2.0*model.road_grip_scale*tires.lateralForce(slip_r,rear_load);
    const double expected_vy_dot=(fyf_nl+fyr_nl)/model.mass-operating.vx*operating.r;
    const double expected_yaw_dot=(model.a*fyf_nl-model.b*fyr_nl)/model.iz;
    require(std::abs(predicted[0]+linear.b[0]*steer+linear.c[0]-
                     working_state[0]-small_dt*expected_vy_dot)<1e-6 &&
            std::abs(predicted[3]+linear.b[3]*steer+linear.c[3]-
                     working_state[3]-small_dt*expected_yaw_dot)<1e-6,
            "Nonlinear affine model misses its operating-point tire forces");
    for (int equation=0;equation<6;++equation)
        require(std::abs(predicted[equation]+linear.b[equation]*steer+
                    linear.c[equation]-working_state[equation]-
                    small_dt*actual_derivative[equation])<1e-6,
                "Three-DOF affine model misses its CarSim operating point");
    for (int variable=0;variable<4;++variable) {
        auto plus=operating,minus=operating;
        double* p=variable==0 ? &plus.vy : variable==1 ? &plus.vx :
                  variable==2 ? &plus.psi : &plus.r;
        double* n=variable==0 ? &minus.vy : variable==1 ? &minus.vx :
                  variable==2 ? &minus.psi : &minus.r;
        *p+=epsilon;
        *n-=epsilon;
        const auto fp=body_derivative(plus),fm=body_derivative(minus);
        for (int equation=0;equation<6;++equation) {
            const double numerical=(fp[equation]-fm[equation])/(2.0*epsilon);
            const double jac=(linear.a[equation][variable]-
                (equation==variable ? 1.0 : 0.0))/small_dt;
            require(std::abs(numerical-jac)<0.01,
                "Three-DOF six-state Jacobian disagrees with nonlinear equations");
        }
    }
    const auto linear_steer=discretizeErrorModel(model,tires,operating,
        steer+epsilon,ax,small_dt);
    const double numeric_steer=2.0*model.road_grip_scale*
        (tires.lateralForce(alpha_f+epsilon,front_load)*(steer+epsilon)-
         tires.lateralForce(alpha_f-epsilon,front_load)*(steer-epsilon))/(2.0*epsilon);
    require(std::isfinite(linear.b[1]) && std::isfinite(linear_steer.b[1]) &&
            std::abs(linear.b[1])>1e-10 &&
            std::abs(linear.a[4][2])>1e-8,
            "Three-DOF longitudinal steering projection or global kinematics missing");
    const double control_dt = 0.05;
    const auto tustin = discretizeErrorModel(model, tires, operating,
                                             steer, ax, control_dt);
    // At a finite sampling period, verify the bilinear identity
    // (I-T*A/2) A_d = I+T*A/2 using numerical continuous Jacobians.
    for (int variable = 0; variable < 6; ++variable) {
        VehicleState plus = operating, minus = operating;
        double* positive = variable == 0 ? &plus.vy : variable == 1 ? &plus.vx :
            variable == 2 ? &plus.psi : variable == 3 ? &plus.r :
            variable == 4 ? &plus.y : &plus.x;
        double* negative = variable == 0 ? &minus.vy : variable == 1 ? &minus.vx :
            variable == 2 ? &minus.psi : variable == 3 ? &minus.r :
            variable == 4 ? &minus.y : &minus.x;
        *positive += epsilon;
        *negative -= epsilon;
        const auto fp = body_derivative(plus), fm = body_derivative(minus);
        for (int row = 0; row < 6; ++row) {
            const double jac = (fp[row] - fm[row]) / (2.0 * epsilon);
            double lhs = tustin.a[row][variable];
            for (int inner = 0; inner < 6; ++inner) {
                VehicleState high = operating, low = operating;
                double* hp = inner == 0 ? &high.vy : inner == 1 ? &high.vx :
                    inner == 2 ? &high.psi : inner == 3 ? &high.r :
                    inner == 4 ? &high.y : &high.x;
                double* lp = inner == 0 ? &low.vy : inner == 1 ? &low.vx :
                    inner == 2 ? &low.psi : inner == 3 ? &low.r :
                    inner == 4 ? &low.y : &low.x;
                *hp += epsilon; *lp -= epsilon;
                lhs -= 0.5 * control_dt *
                    (body_derivative(high)[row] - body_derivative(low)[row]) /
                    (2.0 * epsilon) * tustin.a[inner][variable];
            }
            require(std::abs(lhs - (row == variable ? 1.0 : 0.0) -
                             0.5 * control_dt * jac) < 1e-6,
                    "Tustin discretization does not satisfy its matrix identity");
        }
    }
    const double continuous_input[6] = {cf / model.mass,
        -numeric_steer / model.mass, 0.0, model.a * cf / model.iz,
        0.0, 0.0};
    for (int row = 0; row < 6; ++row) {
        double lhs = tustin.b[row];
        for (int inner = 0; inner < 6; ++inner) {
            VehicleState high = operating, low = operating;
            double* hp = inner == 0 ? &high.vy : inner == 1 ? &high.vx :
                inner == 2 ? &high.psi : inner == 3 ? &high.r :
                inner == 4 ? &high.y : &high.x;
            double* lp = inner == 0 ? &low.vy : inner == 1 ? &low.vx :
                inner == 2 ? &low.psi : inner == 3 ? &low.r :
                inner == 4 ? &low.y : &low.x;
            *hp += epsilon; *lp -= epsilon;
            lhs -= 0.5 * control_dt *
                (body_derivative(high)[row] - body_derivative(low)[row]) /
                (2.0 * epsilon) * tustin.b[inner];
        }
        require(std::abs(lhs - control_dt * continuous_input[row]) < 1e-6,
                "Tustin input matrix disagrees with the continuous steering Jacobian");
    }
    for (const auto [np,nc] : {std::pair{15,8}, std::pair{30,1}}) {
        auto p = config.mpc;
        p.np = np; p.nc = nc;
        LateralMpc mpc(model, p, ref, tires);
        VehicleState state;
        state.x = 50.0; state.vx = model.vx;
        const auto result = mpc.control(state, 0.0);
        double previous = 0.0;
        bool all_moves_feasible = true;
        for (double command : mpc.lastControlMoves()) {
            all_moves_feasible &= std::abs(command) <= p.max_steer + 1e-12 &&
                std::abs(command - previous) <= p.dt * p.max_steer_rate + 1e-12;
            previous = command;
        }
        require(std::isfinite(result.steer) &&
                std::abs(result.steer) <= p.max_steer + 1e-12 &&
                std::abs(result.steer) <= p.dt * p.max_steer_rate + 1e-12 &&
                mpc.lastControlMoves().size() == static_cast<std::size_t>(nc) &&
                all_moves_feasible &&
                mpc.predictedSteeringAt(np - 1) == mpc.lastControlMoves().back(),
                "Incremental MPC steering, rate, or horizon constraints failed");
        auto adjusted = p;
        adjusted.np += 1;
        adjusted.q_y *= 1.1;
        LateralMpc retuned(model, adjusted, ref, tires);
        retuned.adoptPreviousSolution(mpc);
        require(retuned.lastControlMoves() == mpc.lastControlMoves(),
                "Adaptive MPC did not retain the previous steering sequence");
        mpc.setPredictionHorizon(adjusted.np);
        require(mpc.hasLastSolution() &&
                mpc.predictedSteeringAt(adjusted.np - 1) == retuned.lastControlMoves().back(),
                "Changing Np must retain the Nc warm start and update the prediction range");
    }
    for (int nc = 5; nc <= 13; ++nc) {
        auto p = config.mpc;
        p.dt = 0.04;
        p.np = 20;
        p.nc = nc;
        LateralMpc mpc(model, p, ref, tires);
        VehicleState state;
        state.x = 20.0;
        state.vx = model.vx;
        const auto initial = mpc.control(state, 0.0);
        require(initial.converged, "Joint-horizon QP failed before resizing Np");
        const auto warm_start = mpc.lastControlMoves();
        mpc.setPredictionHorizon(56);
        require(mpc.hasLastSolution() && mpc.lastControlMoves() == warm_start,
                "Resizing Np changed the Nc warm start");
        const auto larger = mpc.control(state, initial.steer, initial.steer);
        require(larger.converged && mpc.lastControlMoves().size() == static_cast<std::size_t>(nc),
                "Joint-horizon QP failed after resizing Np");
        require(mpc.predictedSteeringAt(55) == mpc.lastControlMoves().back(),
                "Prediction must hold the final control move beyond Nc");
        for (double value : mpc.predictedStateAt(56, initial.steer))
            require(std::isfinite(value), "Resized prediction produced a nonfinite state");
        p.nc = nc == 13 ? 12 : nc + 1;
        LateralMpc another_episode(model, p, ref, tires);
        another_episode.adoptPreviousSolution(mpc);
        require(!another_episode.hasLastSolution() &&
                another_episode.lastControlMoves().size() == static_cast<std::size_t>(p.nc),
                "An incompatible warm start crossed control horizons");
    }
    {
        auto p = config.mpc;
        p.np = 35; p.nc = 5;
        p.dt = 0.05; // Keep the fixture's 1.75 s preview independent of default.ini.
        // Use the instantaneous-tire fixture here so friction changes the
        // small-slip stiffness as well as the saturation force.
        p.front_relaxation_m = p.rear_relaxation_m = 0.0;
        p.q_tire_slip = 0.0;
        p.q_y = 700.0;
        p.r_delta = 800.0;
        p.max_steer = 0.42;
        p.max_steer_rate = 65.0 * 3.14159265358979323846 / 180.0;
        VehicleState approaching;
        approaching.x = 50.0;
        approaching.vx = 20.0;
        LateralMpc constant_grip(model, p, ref, tires);
        LateralMpc preview_grip(model, p, ref, tires);
        double furthest_station = approaching.x;
        preview_grip.setRoadGripProfile([&furthest_station](double x) {
            furthest_station = std::max(furthest_station, x);
            return x < 60.0 ? 0.8 : 0.4;
        });
        const auto old_command = constant_grip.control(approaching, 0.0);
        const auto new_command = preview_grip.control(approaching, 0.0);
        double max_move_difference = 0.0;
        for (std::size_t i = 0; i < constant_grip.lastControlMoves().size(); ++i)
            max_move_difference = std::max(max_move_difference,
                std::abs(constant_grip.lastControlMoves()[i] -
                         preview_grip.lastControlMoves()[i]));
        require(old_command.converged && new_command.converged &&
                furthest_station > 60.0 &&
                max_move_difference > 1e-6,
                "MPC did not apply the future road-grip profile inside its horizon");
    }
    {
        auto p = config.mpc;
        p.np = 13; p.nc = 7;
        LateralMpc mpc(model, p, ref, tires);
        VehicleState approaching;
        approaching.vx = 80.0 / 3.6;
        const auto result = mpc.control(approaching, 0.0);
        require(result.converged &&
                result.iterations <= p.admm_max_iterations,
                "Incremental LTV QP failed with curved-path preview");
        p.stage_weight_lambda = 1.0;
        LateralMpc far_weighted(model, p, ref, tires);
        const auto weighted = far_weighted.control(approaching, 0.0);
        double move_difference = 0.0;
        for (std::size_t j = 0; j < mpc.lastControlMoves().size(); ++j)
            move_difference = std::max(move_difference,
                std::abs(mpc.lastControlMoves()[j] - far_weighted.lastControlMoves()[j]));
        require(weighted.converged &&
                move_difference > 1e-8,
                "Prediction-step exponential weights did not enter the QP");
    }
    {
        auto p = config.mpc;
        LateralMpc mpc(model, p, ref, tires);
        VehicleState risky;
        risky.vx = 95.0 / 3.6;
        risky.vy = risky.vx * 0.13;
        risky.alpha_front = 0.8;
        risky.alpha_rear = 0.8;
        risky.fy_front = 2500.0;
        risky.fy_rear = 2500.0;
        const auto result = mpc.control(risky, 0.0);
        require(result.iterations > 0 && result.prediction_failure.empty() &&
                std::isfinite(result.steer) &&
                std::abs(result.steer) <= p.dt * effectiveSteerRate(p, risky.vx) + 1e-12,
                "High sideslip must still produce a feasible MPC move");
        risky.vx = 0.0;
        const auto held = mpc.control(risky, result.steer);
        require(!held.converged && !held.prediction_failure.empty() && held.steer == result.steer &&
                !mpc.hasLastSolution() && std::all_of(mpc.lastControlMoves().begin(),
                    mpc.lastControlMoves().end(), [&](double value) { return value == held.steer; }),
                "Invalid operating point must hold the previous applied steering");
    }
    for (int bad_case = 0; bad_case < 5; ++bad_case) {
        auto p = config.mpc;
        auto invalid_vehicle = model;
        if (bad_case == 0) p.q_y = -1.0;
        if (bad_case == 1) p.dt = std::numeric_limits<double>::quiet_NaN();
        if (bad_case == 2) p.admm_primal_tol = std::numeric_limits<double>::infinity();
        if (bad_case == 3) p.terminal_scale = -1.0;
        if (bad_case == 4) invalid_vehicle.iz = 0.0;
        bool rejected = false;
        try { LateralMpc invalid(invalid_vehicle, p, ref, tires); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Invalid numerical MPC inputs must fail before building the QP");
    }
    std::cout << "PASS: CarSim-based MPC optimization constraints\n";
}

void testIncrementalClosedLoop() {
    const auto path = std::filesystem::temp_directory_path() /
        "mpc_incremental_straight_fixture.par";
    {
        std::ofstream out(path);
        out << "set_description path_id Straight East\nLTARG_TABLE SPLINE_FLAT\n"
               "0, 0\n100, 0\n200, 0\nENDTABLE\n";
    }
    const auto reference = DoubleLaneChange::fromCarSimParsfile(path);
    std::filesystem::remove(path);
    TireTable tires(std::string(PROJECT_SOURCE_DIR) + "/configs/magic_tire.csv");
    auto settings = loadConfig(std::string(PROJECT_SOURCE_DIR) + "/configs/default.ini").mpc;
    settings.np = 20;
    settings.nc = 7;
    // This synthetic plant uses instantaneous cornering forces.
    settings.front_relaxation_m = settings.rear_relaxation_m = 0.0;
    settings.q_tire_slip = 0.0;
    VehicleParameters vehicle;
    vehicle.mass = 1501.0; vehicle.iz = 2192.089539;
    vehicle.a = 1.049562958; vehicle.b = 1.860437042;
    vehicle.road_grip_scale = 0.8; vehicle.vx = 15.0;
    const auto [front_load, rear_load] = staticWheelLoads(vehicle);
    const double cf = 2.0 * vehicle.road_grip_scale *
        tires.corneringStiffness(front_load);
    const double cr = 2.0 * vehicle.road_grip_scale *
        tires.corneringStiffness(rear_load);
    {
        auto weighted = settings;
        weighted.r_delta_change = 100000.0;
        VehicleState state;
        LateralMpc steady(vehicle, weighted, reference, tires);
        LateralMpc turning(vehicle, weighted, reference, tires);
        const auto a = steady.control(state, 0.0, 0.0);
        const auto b = turning.control(state, 0.0, 0.005);
        require(a.converged && b.converged && b.steer > a.steer + 1e-6,
                "Steering rate change penalty did not use the preceding applied increment");
    }
    for (const double speed : {30.0 / 3.6, 15.0}) {
        vehicle.vx = speed;
        LateralMpc mpc(vehicle, settings, reference, tires);
        VehicleState state;
        state.vx = speed;
        state.y = 0.10;
        double previous_steer = 0.0;
        double previous_increment = 0.0;
        int converged_steps = 0;
        for (int step = 0; step < 40; ++step) {
            const auto command = mpc.control(state, previous_steer, previous_increment);
            require(std::isfinite(command.steer) &&
                    std::abs(command.steer) <= settings.max_steer + 1e-12 &&
                    std::abs(command.steer - previous_steer) <=
                        settings.max_steer_rate * settings.dt + 1e-12,
                    "Incremental closed-loop command violates actuator constraints");
            converged_steps += command.converged ? 1 : 0;
            previous_increment = command.steer - previous_steer;
            previous_steer = command.steer;
            for (int substep = 0; substep < 10; ++substep) {
                const double h = settings.dt / 10.0;
                const double fyf = cf * (command.steer -
                    (state.vy + vehicle.a * state.r) / state.vx);
                const double fyr = cr * ((vehicle.b * state.r - state.vy) / state.vx);
                const double vy_dot = (fyf + fyr) / vehicle.mass - state.vx * state.r;
                const double r_dot = (vehicle.a * fyf - vehicle.b * fyr) / vehicle.iz;
                state.x += h * (state.vx * std::cos(state.psi) -
                                state.vy * std::sin(state.psi));
                state.y += h * (state.vx * std::sin(state.psi) +
                                state.vy * std::cos(state.psi));
                state.psi += h * state.r;
                state.vy += h * vy_dot;
                state.r += h * r_dot;
            }
        }
        require(converged_steps >= 35 && std::abs(state.y) < 0.08,
                "Incremental LTV-MPC did not recover a small straight-road offset");
    }
    std::cout << "PASS: incremental LTV-MPC closes the nonlinear three-DOF loop\n";
}
void testRateAwareTuning() {
    RlConfig config;
    config.action_execution_mode = "incremental_log_rate_v1";
    config.min_np = 20;
    config.max_np = 24;
    config.nominal_np = 22;
    config.max_np_change_per_decision = 2;
    config.max_weight_ratio_per_decision = 1.30;
    auto state = neutralRlAction(config);
    auto request = state;
    const auto raised = advanceRlTuning({.75, 1., -1., .5}, state, config, &request);
    require(raised.np == 24 && request.np == 24, "Signed Np rounding must move a half-step away from zero");
    require(std::abs(raised.q_y/state.q_y-1.08) < 1e-12 &&
            std::abs(raised.q_psi/state.q_psi-1./1.08) < 1e-12 &&
            std::abs(raised.r_delta/state.r_delta-std::sqrt(1.08)) < 1e-12,
            "Wrong logarithmic weight increment");
    const auto held = advanceRlTuning({}, raised, config, &request);
    require(held.np == raised.np && held.q_y == raised.q_y && held.q_psi == raised.q_psi &&
            held.r_delta == raised.r_delta, "Zero must hold the executed parameters");
    state = raised;
    state.q_y = config.maxWeight(0);
    state.q_psi = config.minWeight(1);
    const auto bounded = advanceRlTuning({1., 1., -1., 0.}, state, config, &request);
    require(bounded.np == 24 && request.np == 26 && bounded.q_y == state.q_y &&
            request.q_y > bounded.q_y && bounded.q_psi == state.q_psi && request.q_psi < bounded.q_psi,
            "Boundary clipping must preserve the out-of-bounds request in the audit");
    require(advanceRlTuning({-.25, 0., 0., 0.}, state, config).np == 23, "Negative half-steps must round away from zero");
    config.np_step = 2;
    require(advanceRlTuning({-.5, 0., 0., 0.}, state, config).np == 22, "Increment must stay on the configured Np grid");
}
} // namespace
int main() {
    try {
        testReference();
        testTireZeroLoadColumn();
        testConfig();
        testCarSimBrowserResultSync();
        testCarSimIo();
        testCarSimRackSteeringLimit();
        testCarSimMpcModel();
        testRlModule();
        testRateAwareTuning();
        testMpcConstraints();
        testIncrementalClosedLoop();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
