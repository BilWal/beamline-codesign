// enigma_g4: Compile-once multithreaded Geant4 11.5.0 worker for ENiGMA-Opt.
// Reads geometry & run parameters at runtime (key = value), runs native CheckOverlaps(),
// and outputs JSON efficiency metrics (beta, gamma singles/add-back, beta-gamma coincidence).

#include "G4Accumulable.hh"
#include "G4AccumulableManager.hh"
#include "G4Box.hh"
#include "G4ComptonScattering.hh"
#include "G4Electron.hh"
#include "G4Event.hh"
#include "G4FieldManager.hh"
#include "G4Gamma.hh"
#include "G4GammaConversion.hh"
#include "G4LogicalVolume.hh"
#include "G4MagneticField.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4PhotoElectricEffect.hh"
#include "G4PhysicalConstants.hh"
#include "G4PhysicsListHelper.hh"
#include "G4Positron.hh"
#include "G4RayleighScattering.hh"
#include "G4RotationMatrix.hh"
#include "G4Run.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SubtractionSolid.hh"
#include "G4SystemOfUnits.hh"
#include "G4TransportationManager.hh"
#include "G4Tubs.hh"
#include "G4UserEventAction.hh"
#include "G4UserRunAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPhysicsList.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4eBremsstrahlung.hh"
#include "G4eIonisation.hh"
#include "G4eMultipleScattering.hh"
#include "G4eplusAnnihilation.hh"
#include "Randomize.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct EnigmaConfig {
    std::string mode = "mono_gamma";  // mono_gamma | beta_gamma | benchmark_vacuum | benchmark_slab
    int n_events = 20000;
    int n_threads = 4;
    long seed = 42;
    double gamma_energy_kev = 778.9;
    double beta_endpoint_kev = 4000.0;
    double beta_asymmetry_ap = 0.0;   // W(theta) = 1 + AP * cos(theta)
    double spot_sigma_mm = 2.0;

    std::string foil_material = "G4_Al";
    double foil_thickness_mm = 0.05;

    double chamber_id_mm = 100.0;
    double chamber_wall_mm = 2.0;
    std::string chamber_material = "G4_STAINLESS-STEEL";
    double chamber_length_mm = 380.0;
    double endcap_thickness_mm = 2.0;

    std::string beta_material = "G4_PLASTIC_SC_VINYLTOLUENE";
    double beta_width_mm = 40.0;
    double beta_height_mm = 40.0;
    double beta_thickness_mm = 3.0;
    double beta_distance_mm = 7.0;
    double beta_bore_diameter_mm = 8.0;
    double beta_threshold_kev = 50.0;

    bool frame_enabled = true;
    double frame_holder_outer_radius_mm = 42.0;
    double frame_holder_thickness_mm = 3.0;
    std::string frame_holder_material = "G4_POLYCARBONATE";
    double frame_rod_radius_mm = 2.0;
    double frame_rod_bolt_circle_mm = 44.5;
    std::string frame_rod_material = "G4_C";
    double frame_pcb_thickness_mm = 1.6;
    std::string frame_pcb_material = "G4_SILICON_DIOXIDE";

    double coil_r_in_mm = 65.0;
    double coil_r_out_mm = 135.0;
    double coil_width_mm = 55.0;
    double coil_clear_gap_mm = 104.0;
    double b_field_gauss = 800.0;

    int hpge_n_perp = 2;
    bool hpge_include_collinear = true;
    double hpge_crystal_radius_mm = 21.5;
    double hpge_crystal_length_mm = 70.0;
    double hpge_crystal_offset_mm = 22.5;
    double hpge_crystal_dead_layer_mm = 0.7;
    double hpge_crystal_core_radius_mm = 5.0;
    double hpge_crystal_core_depth_mm = 52.0;
    double hpge_cryostat_width_mm = 96.0;
    double hpge_cryostat_wall_mm = 1.5;
    double hpge_cryostat_front_gap_mm = 5.0;
    double hpge_perp_face_dist_mm = 58.0;
    double hpge_collinear_face_dist_mm = 196.0;
    double hpge_energy_window_kev = 5.0;

    bool check_overlaps = true;
};

static std::string trim(const std::string& s) {
    const auto start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

static EnigmaConfig parse_config(const std::string& path) {
    EnigmaConfig c;
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open config file: " + path);
    }
    std::string line;
    std::map<std::string, std::string> kv;
    while (std::getline(in, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = trim(line.substr(0, eq));
        std::string v = trim(line.substr(eq + 1));
        if (!k.empty()) kv[k] = v;
    }
    auto get_d = [&](const std::string& k, double& dst) {
        if (kv.count(k)) dst = std::stod(kv[k]);
    };
    auto get_i = [&](const std::string& k, int& dst) {
        if (kv.count(k)) dst = std::stoi(kv[k]);
    };
    auto get_b = [&](const std::string& k, bool& dst) {
        if (kv.count(k)) dst = (kv[k] == "1" || kv[k] == "true" || kv[k] == "True");
    };
    auto get_s = [&](const std::string& k, std::string& dst) {
        if (kv.count(k)) dst = kv[k];
    };

    get_s("mode", c.mode);
    get_i("n_events", c.n_events);
    get_i("n_threads", c.n_threads);
    if (kv.count("seed")) c.seed = std::stol(kv["seed"]);
    get_d("gamma_energy_kev", c.gamma_energy_kev);
    get_d("beta_endpoint_kev", c.beta_endpoint_kev);
    get_d("beta_asymmetry_ap", c.beta_asymmetry_ap);
    get_d("spot_sigma_mm", c.spot_sigma_mm);
    get_s("foil_material", c.foil_material);
    get_d("foil_thickness_mm", c.foil_thickness_mm);
    get_d("chamber_id_mm", c.chamber_id_mm);
    get_d("chamber_wall_mm", c.chamber_wall_mm);
    get_s("chamber_material", c.chamber_material);
    get_d("chamber_length_mm", c.chamber_length_mm);
    get_d("endcap_thickness_mm", c.endcap_thickness_mm);
    get_s("beta_material", c.beta_material);
    get_d("beta_width_mm", c.beta_width_mm);
    get_d("beta_height_mm", c.beta_height_mm);
    get_d("beta_thickness_mm", c.beta_thickness_mm);
    get_d("beta_distance_mm", c.beta_distance_mm);
    get_d("beta_bore_diameter_mm", c.beta_bore_diameter_mm);
    get_d("beta_threshold_kev", c.beta_threshold_kev);
    get_b("frame_enabled", c.frame_enabled);
    get_d("frame_holder_outer_radius_mm", c.frame_holder_outer_radius_mm);
    get_d("frame_holder_thickness_mm", c.frame_holder_thickness_mm);
    get_s("frame_holder_material", c.frame_holder_material);
    get_d("frame_rod_radius_mm", c.frame_rod_radius_mm);
    get_d("frame_rod_bolt_circle_mm", c.frame_rod_bolt_circle_mm);
    get_s("frame_rod_material", c.frame_rod_material);
    get_d("frame_pcb_thickness_mm", c.frame_pcb_thickness_mm);
    get_s("frame_pcb_material", c.frame_pcb_material);
    get_d("coil_r_in_mm", c.coil_r_in_mm);
    get_d("coil_r_out_mm", c.coil_r_out_mm);
    get_d("coil_width_mm", c.coil_width_mm);
    get_d("coil_clear_gap_mm", c.coil_clear_gap_mm);
    get_d("b_field_gauss", c.b_field_gauss);
    get_i("hpge_n_perp", c.hpge_n_perp);
    get_b("hpge_include_collinear", c.hpge_include_collinear);
    get_d("hpge_crystal_radius_mm", c.hpge_crystal_radius_mm);
    get_d("hpge_crystal_length_mm", c.hpge_crystal_length_mm);
    get_d("hpge_crystal_offset_mm", c.hpge_crystal_offset_mm);
    get_d("hpge_crystal_dead_layer_mm", c.hpge_crystal_dead_layer_mm);
    get_d("hpge_crystal_core_radius_mm", c.hpge_crystal_core_radius_mm);
    get_d("hpge_crystal_core_depth_mm", c.hpge_crystal_core_depth_mm);
    get_d("hpge_cryostat_width_mm", c.hpge_cryostat_width_mm);
    get_d("hpge_cryostat_wall_mm", c.hpge_cryostat_wall_mm);
    get_d("hpge_cryostat_front_gap_mm", c.hpge_cryostat_front_gap_mm);
    get_d("hpge_perp_face_dist_mm", c.hpge_perp_face_dist_mm);
    get_d("hpge_collinear_face_dist_mm", c.hpge_collinear_face_dist_mm);
    get_d("hpge_energy_window_kev", c.hpge_energy_window_kev);
    get_b("check_overlaps", c.check_overlaps);
    return c;
}

class EnigmaPhysicsList : public G4VUserPhysicsList {
public:
    EnigmaPhysicsList() {
        SetVerboseLevel(0);
        SetDefaultCutValue(0.1 * mm);
    }

    void ConstructParticle() override {
        G4Gamma::GammaDefinition();
        G4Electron::ElectronDefinition();
        G4Positron::PositronDefinition();
    }

    void ConstructProcess() override {
        AddTransportation();
        auto* ph = G4PhysicsListHelper::GetPhysicsListHelper();

        auto* gamma = G4Gamma::GammaDefinition();
        ph->RegisterProcess(new G4PhotoElectricEffect(), gamma);
        ph->RegisterProcess(new G4ComptonScattering(), gamma);
        ph->RegisterProcess(new G4GammaConversion(), gamma);
        ph->RegisterProcess(new G4RayleighScattering(), gamma);

        auto* elec = G4Electron::ElectronDefinition();
        ph->RegisterProcess(new G4eMultipleScattering(), elec);
        ph->RegisterProcess(new G4eIonisation(), elec);
        ph->RegisterProcess(new G4eBremsstrahlung(), elec);

        auto* posi = G4Positron::PositronDefinition();
        ph->RegisterProcess(new G4eMultipleScattering(), posi);
        ph->RegisterProcess(new G4eIonisation(), posi);
        ph->RegisterProcess(new G4eBremsstrahlung(), posi);
        ph->RegisterProcess(new G4eplusAnnihilation(), posi);
    }
};

// Exact 3D axisymmetric Biot-Savart Helmholtz pair magnetic field for Geant4 tracking
class EnigmaHelmholtzField : public G4MagneticField {
public:
    EnigmaHelmholtzField(double r_mean_mm, double center_sep_mm, double b0_gauss)
        : a_(r_mean_mm * mm), zc_(0.5 * center_sep_mm * mm), b0_(b0_gauss * gauss) {
        // Normalization so Bz(0, 0, 0) == b0_ exactly
        const double denom = std::pow(a_ * a_ + zc_ * zc_, 1.5);
        scale_ = (denom > 0.0) ? (b0_ * denom / (a_ * a_)) : 0.0;
    }

    void GetFieldValue(const G4double point[4], G4double* bfield) const override {
        const double x = point[0];
        const double y = point[1];
        const double z = point[2];
        const double r = std::hypot(x, y);

        double br_tot = 0.0;
        double bz_tot = 0.0;

        for (double z0 : {-zc_, zc_}) {
            const double zeta = z - z0;
            if (r < 1e-6 * mm) {
                bz_tot += 0.5 * scale_ * (a_ * a_) / std::pow(a_ * a_ + zeta * zeta, 1.5);
            } else {
                const double alpha2 = std::max((a_ - r) * (a_ - r) + zeta * zeta, 1e-6 * mm * mm);
                const double beta2 = (a_ + r) * (a_ + r) + zeta * zeta;
                const double beta = std::sqrt(beta2);
                const double m = std::clamp(4.0 * a_ * r / beta2, 0.0, 1.0 - 1e-12);
                const double k = std::sqrt(m);
                const double kv = std::comp_ellint_1(k);
                const double ev = std::comp_ellint_2(k);
                const double pref = (scale_ / (2.0 * pi)) / beta;
                bz_tot += pref * (kv + ((a_ * a_ - r * r - zeta * zeta) / alpha2) * ev);
                br_tot += pref * (zeta / r) * (-kv + ((a_ * a_ + r * r + zeta * zeta) / alpha2) * ev);
            }
        }

        if (r > 1e-6 * mm) {
            bfield[0] = br_tot * (x / r);
            bfield[1] = br_tot * (y / r);
        } else {
            bfield[0] = 0.0;
            bfield[1] = 0.0;
        }
        bfield[2] = bz_tot;
    }

private:
    double a_;
    double zc_;
    double b0_;
    double scale_;
};

class EnigmaDetectorConstruction : public G4VUserDetectorConstruction {
public:
    explicit EnigmaDetectorConstruction(const EnigmaConfig& cfg) : cfg_(cfg) {}

    bool has_overlap() const { return has_overlap_; }
    const std::string& overlap_volume() const { return overlap_volume_; }

    void ConstructSDandField() override {
        if (cfg_.mode == "benchmark_vacuum" || cfg_.mode == "benchmark_slab") return;
        if (std::abs(cfg_.b_field_gauss) < 1e-6) return;

        const double r_mean = 0.5 * (cfg_.coil_r_in_mm + cfg_.coil_r_out_mm);
        const double sep = cfg_.coil_clear_gap_mm + cfg_.coil_width_mm;
        auto* field = new EnigmaHelmholtzField(r_mean, sep, cfg_.b_field_gauss);
        auto* fm = G4TransportationManager::GetTransportationManager()->GetFieldManager();
        fm->SetDetectorField(field);
        fm->CreateChordFinder(field);
    }

    G4VPhysicalVolume* Construct() override {
        auto* nist = G4NistManager::Instance();
        const bool is_vac_bench = (cfg_.mode == "benchmark_vacuum");
        const bool is_slab_bench = (cfg_.mode == "benchmark_slab");

        auto* mat_world = nist->FindOrBuildMaterial(
            (is_vac_bench || is_slab_bench) ? "G4_Galactic" : "G4_AIR");
        auto* mat_vac = nist->FindOrBuildMaterial("G4_Galactic");
        auto* mat_ch = nist->FindOrBuildMaterial(cfg_.chamber_material);
        auto* mat_foil = nist->FindOrBuildMaterial(cfg_.foil_material);
        auto* mat_beta = nist->FindOrBuildMaterial(cfg_.beta_material);
        auto* mat_cu = nist->FindOrBuildMaterial("G4_Cu");
        auto* mat_al = nist->FindOrBuildMaterial("G4_Al");
        auto* mat_ge = nist->FindOrBuildMaterial("G4_Ge");

        auto* solid_world = new G4Box("World", 600.0 * mm, 600.0 * mm, 600.0 * mm);
        auto* logic_world = new G4LogicalVolume(solid_world, mat_world, "World");
        auto* phys_world = new G4PVPlacement(
            nullptr, G4ThreeVector(), logic_world, "World", nullptr, false, 0, false);

        auto check_pv = [&](G4VPhysicalVolume* pv) {
            if (cfg_.check_overlaps && pv->CheckOverlaps(1000, 0.0, false)) {
                has_overlap_ = true;
                overlap_volume_ = pv->GetName();
            }
        };

        if (is_slab_bench) {
            // Simple slab + scorer along +x for exact Beer-Lambert attenuation verification
            auto* slab_s = new G4Box(
                "TestSlab", 0.5 * cfg_.chamber_wall_mm * mm, 100.0 * mm, 100.0 * mm);
            auto* slab_l = new G4LogicalVolume(slab_s, mat_ch, "TestSlab");
            check_pv(new G4PVPlacement(
                nullptr, G4ThreeVector(50.0 * mm, 0, 0), slab_l, "TestSlab",
                logic_world, false, 0, false));

            auto* det_s = new G4Box("SlabScorer", 1.0 * mm, 100.0 * mm, 100.0 * mm);
            auto* det_l = new G4LogicalVolume(det_s, mat_ge, "SlabScorer");
            check_pv(new G4PVPlacement(
                nullptr, G4ThreeVector(150.0 * mm, 0, 0), det_l, "SlabScorer",
                logic_world, false, 0, false));
            return phys_world;
        }

        if (is_vac_bench) {
            // Single bare square scorer at z = +beta_distance_mm in vacuum for exact solid angle check
            auto* det_s = new G4Box(
                "BetaDown",
                0.5 * cfg_.beta_width_mm * mm,
                0.5 * cfg_.beta_height_mm * mm,
                0.5 * cfg_.beta_thickness_mm * mm);
            auto* det_l = new G4LogicalVolume(det_s, mat_ge, "BetaDown");
            check_pv(new G4PVPlacement(
                nullptr,
                G4ThreeVector(0, 0, (cfg_.beta_distance_mm + 0.5 * cfg_.beta_thickness_mm) * mm),
                det_l, "BetaDown", logic_world, false, 0, false));
            return phys_world;
        }

        // --- 1. CF100 Vacuum Chamber & Vacuum Interior ---
        const double r_in = 0.5 * cfg_.chamber_id_mm * mm;
        const double r_out = (0.5 * cfg_.chamber_id_mm + cfg_.chamber_wall_mm) * mm;
        const double half_len = 0.5 * cfg_.chamber_length_mm * mm;

        auto* wall_s = new G4Tubs("ChamberWall", r_in, r_out, half_len, 0.0, twopi);
        auto* wall_l = new G4LogicalVolume(wall_s, mat_ch, "ChamberWall");
        check_pv(new G4PVPlacement(
            nullptr, G4ThreeVector(), wall_l, "ChamberWall", logic_world, false, 0, false));

        auto* endcap_s = new G4Tubs(
            "ChamberEndcap", 0.0, r_out, 0.5 * cfg_.endcap_thickness_mm * mm, 0.0, twopi);
        auto* endcap_l = new G4LogicalVolume(endcap_s, mat_ch, "ChamberEndcap");
        check_pv(new G4PVPlacement(
            nullptr,
            G4ThreeVector(0, 0, half_len + 0.5 * cfg_.endcap_thickness_mm * mm),
            endcap_l, "ChamberEndcap", logic_world, false, 0, false));

        auto* vac_s = new G4Tubs("ChamberVacuum", 0.0, r_in, half_len, 0.0, twopi);
        auto* vac_l = new G4LogicalVolume(vac_s, mat_vac, "ChamberVacuum");
        check_pv(new G4PVPlacement(
            nullptr, G4ThreeVector(), vac_l, "ChamberVacuum", logic_world, false, 0, false));

        // --- 2. Implantation Foil ---
        if (cfg_.foil_thickness_mm > 1e-4) {
            auto* foil_s = new G4Tubs(
                "ImplantFoil", 0.0, 10.0 * mm, 0.5 * cfg_.foil_thickness_mm * mm, 0.0, twopi);
            auto* foil_l = new G4LogicalVolume(foil_s, mat_foil, "ImplantFoil");
            check_pv(new G4PVPlacement(
                nullptr, G4ThreeVector(), foil_l, "ImplantFoil", vac_l, false, 0, false));
        }

        // --- 3. EJ-200 Beta Detectors (Downstream solid + Upstream bored) ---
        const double bw = 0.5 * cfg_.beta_width_mm * mm;
        const double bh = 0.5 * cfg_.beta_height_mm * mm;
        const double bt = 0.5 * cfg_.beta_thickness_mm * mm;
        const double bdist = cfg_.beta_distance_mm * mm;

        auto* beta_down_s = new G4Box("BetaDown", bw, bh, bt);
        auto* beta_down_l = new G4LogicalVolume(beta_down_s, mat_beta, "BetaDown");
        check_pv(new G4PVPlacement(
            nullptr, G4ThreeVector(0, 0, bdist + bt), beta_down_l, "BetaDown",
            vac_l, false, 0, false));

        auto* beta_up_box = new G4Box("BetaUpBox", bw, bh, bt);
        G4VSolid* beta_up_s = beta_up_box;
        if (cfg_.beta_bore_diameter_mm > 0.1) {
            auto* bore_s = new G4Tubs(
                "BetaBore", 0.0, 0.5 * cfg_.beta_bore_diameter_mm * mm, bt * 2.0, 0.0, twopi);
            beta_up_s = new G4SubtractionSolid("BetaUp", beta_up_box, bore_s);
        }
        auto* beta_up_l = new G4LogicalVolume(beta_up_s, mat_beta, "BetaUp");
        check_pv(new G4PVPlacement(
            nullptr, G4ThreeVector(0, 0, -(bdist + bt)), beta_up_l, "BetaUp",
            vac_l, false, 0, false));

        // --- 3b. Optional Inner Support Frame (Carbon-Fiber Rods + 3D-Printed Holders + SiPM PCB) ---
        if (cfg_.frame_enabled) {
            auto* mat_hold = nist->FindOrBuildMaterial(cfg_.frame_holder_material);
            auto* mat_rod = nist->FindOrBuildMaterial(cfg_.frame_rod_material);
            auto* mat_pcb = nist->FindOrBuildMaterial(cfg_.frame_pcb_material);

            // Annular holder plates framing the square EJ-200 scintillators
            const double hr_out = cfg_.frame_holder_outer_radius_mm * mm;
            const double ht = 0.5 * cfg_.frame_holder_thickness_mm * mm;
            auto* hold_disk = new G4Tubs("HolderDisk", 0.0, hr_out, ht, 0.0, twopi);
            auto* hold_cut = new G4Box("HolderCut", bw + 0.2 * mm, bh + 0.2 * mm, ht * 2.0);
            auto* hold_s = new G4SubtractionSolid("BetaHolder", hold_disk, hold_cut);
            auto* hold_l = new G4LogicalVolume(hold_s, mat_hold, "BetaHolder");
            check_pv(new G4PVPlacement(
                nullptr, G4ThreeVector(0, 0, bdist + bt), hold_l, "BetaHolderDown",
                vac_l, false, 0, false));
            check_pv(new G4PVPlacement(
                nullptr, G4ThreeVector(0, 0, -(bdist + bt)), hold_l, "BetaHolderUp",
                vac_l, false, 1, false));

            // SiPM PCB backing behind each EJ-200 scintillator
            if (cfg_.frame_pcb_thickness_mm > 0.05) {
                const double pt = 0.5 * cfg_.frame_pcb_thickness_mm * mm;
                const double z_pcb = bdist + 2.0 * bt + pt + 0.2 * mm;
                auto* pcb_down_s = new G4Box("SiPMPCBDown", bw, bh, pt);
                auto* pcb_down_l = new G4LogicalVolume(pcb_down_s, mat_pcb, "SiPMPCBDown");
                check_pv(new G4PVPlacement(
                    nullptr, G4ThreeVector(0, 0, z_pcb), pcb_down_l, "SiPMPCBDown",
                    vac_l, false, 0, false));

                auto* pcb_up_box = new G4Box("SiPMPCBUpBox", bw, bh, pt);
                G4VSolid* pcb_up_s = pcb_up_box;
                if (cfg_.beta_bore_diameter_mm > 0.1) {
                    auto* pbore = new G4Tubs(
                        "PCBBore", 0.0, 0.5 * cfg_.beta_bore_diameter_mm * mm, pt * 2.0, 0.0, twopi);
                    pcb_up_s = new G4SubtractionSolid("SiPMPCBUp", pcb_up_box, pbore);
                }
                auto* pcb_up_l = new G4LogicalVolume(pcb_up_s, mat_pcb, "SiPMPCBUp");
                check_pv(new G4PVPlacement(
                    nullptr, G4ThreeVector(0, 0, -z_pcb), pcb_up_l, "SiPMPCBUp",
                    vac_l, false, 0, false));
            }

            // 4 Carbon-Fiber support rods on bolt circle outside holder plates, inside CF100 wall
            const double rod_r = cfg_.frame_rod_radius_mm * mm;
            const double rod_hl = half_len - 2.0 * mm;
            const double r_bc = cfg_.frame_rod_bolt_circle_mm * mm;
            auto* rod_s = new G4Tubs("CFRod", 0.0, rod_r, rod_hl, 0.0, twopi);
            auto* rod_l = new G4LogicalVolume(rod_s, mat_rod, "CFRod");
            const double inv_s2 = 1.0 / std::sqrt(2.0);
            const double rsigns[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
            for (int k = 0; k < 4; ++k) {
                check_pv(new G4PVPlacement(
                    nullptr,
                    G4ThreeVector(rsigns[k][0] * r_bc * inv_s2, rsigns[k][1] * r_bc * inv_s2, 0.0),
                    rod_l,
                    "CFRod" + std::to_string(k),
                    vac_l,
                    false,
                    k,
                    false));
            }
        }

        // --- 4. Copper Helmholtz Coils ---
        const double z_coil_c = 0.5 * (cfg_.coil_clear_gap_mm + cfg_.coil_width_mm) * mm;
        auto* coil_s = new G4Tubs(
            "HelmholtzCoil",
            cfg_.coil_r_in_mm * mm,
            cfg_.coil_r_out_mm * mm,
            0.5 * cfg_.coil_width_mm * mm,
            0.0,
            twopi);
        auto* coil_l = new G4LogicalVolume(coil_s, mat_cu, "HelmholtzCoil");
        check_pv(new G4PVPlacement(
            nullptr, G4ThreeVector(0, 0, z_coil_c), coil_l, "HelmholtzCoilPos",
            logic_world, false, 0, false));
        check_pv(new G4PVPlacement(
            nullptr, G4ThreeVector(0, 0, -z_coil_c), coil_l, "HelmholtzCoilNeg",
            logic_world, false, 1, false));

        // --- 5. HPGe Clovers (4 Ge crystals per Al cryostat housing) ---
        const double cw = cfg_.hpge_cryostat_width_mm * mm;
        const double cwall = cfg_.hpge_cryostat_wall_mm * mm;
        const double cgap = cfg_.hpge_cryostat_front_gap_mm * mm;
        const double cr_r = cfg_.hpge_crystal_radius_mm * mm;
        const double cr_l = cfg_.hpge_crystal_length_mm * mm;
        const double cr_off = cfg_.hpge_crystal_offset_mm * mm;
        const double clen = cr_l + cgap + 12.0 * mm;

        auto place_clover = [&](int clover_id, const G4ThreeVector& pos, G4RotationMatrix* rot) {
            const std::string pfx = "Clover" + std::to_string(clover_id);
            auto* house_s = new G4Box(pfx + "_Al", 0.5 * cw, 0.5 * cw, 0.5 * clen);
            auto* house_l = new G4LogicalVolume(house_s, mat_al, pfx + "_Al");
            check_pv(new G4PVPlacement(
                rot, pos, house_l, pfx + "_Al", logic_world, false, clover_id, false));

            auto* cav_s = new G4Box(
                pfx + "_Vac", 0.5 * cw - cwall, 0.5 * cw - cwall, 0.5 * clen - cwall);
            auto* cav_l = new G4LogicalVolume(cav_s, mat_vac, pfx + "_Vac");
            check_pv(new G4PVPlacement(
                nullptr, G4ThreeVector(), cav_l, pfx + "_Vac", house_l, false, 0, false));

            // Local -z face of cryostat faces the source; crystals start at -clen/2 + cwall + cgap
            const double z_crys = -0.5 * clen + cwall + cgap + 0.5 * cr_l;
            const double dl = std::max(0.0, cfg_.hpge_crystal_dead_layer_mm * mm);
            const double core_r = std::max(0.0, cfg_.hpge_crystal_core_radius_mm * mm);
            const double core_d = std::max(0.0, cfg_.hpge_crystal_core_depth_mm * mm);

            const double act_r = cr_r - dl;
            const double act_l = cr_l - dl;

            auto* dead_s = new G4Tubs(pfx + "_GeDead", 0.0, cr_r, 0.5 * cr_l, 0.0, twopi);
            auto* dead_l = new G4LogicalVolume(dead_s, mat_ge, "HPGeDeadLayer");

            auto* ge_s = new G4Tubs(pfx + "_GeAct", 0.0, act_r, 0.5 * act_l, 0.0, twopi);
            auto* ge_l = new G4LogicalVolume(ge_s, mat_ge, "HPGeCrystal");

            if (core_r > 0.1 * mm && core_d > 0.5 * mm) {
                auto* core_s = new G4Tubs(pfx + "_Core", 0.0, core_r, 0.5 * core_d, 0.0, twopi);
                auto* core_l = new G4LogicalVolume(core_s, mat_vac, "HPGeCoreHole");
                // Core hole starts at rear (+z) face of active crystal and extends inward
                check_pv(new G4PVPlacement(
                    nullptr,
                    G4ThreeVector(0, 0, 0.5 * act_l - 0.5 * core_d),
                    core_l,
                    "HPGeCoreHole",
                    ge_l,
                    false,
                    0,
                    false));
            }

            const double signs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
            for (int k = 0; k < 4; ++k) {
                const int copy_no = clover_id * 4 + k;
                if (dl > 1e-4 * mm) {
                    // Place outer dead-layer shell, then active Ge shifted +0.5*dl toward rear
                    auto* dead_inst_l = new G4LogicalVolume(dead_s, mat_ge, "HPGeDeadLayer");
                    check_pv(new G4PVPlacement(
                        nullptr,
                        G4ThreeVector(signs[k][0] * cr_off, signs[k][1] * cr_off, z_crys),
                        dead_inst_l,
                        "HPGeDeadLayer",
                        cav_l,
                        false,
                        copy_no,
                        false));
                    check_pv(new G4PVPlacement(
                        nullptr,
                        G4ThreeVector(0, 0, 0.5 * dl),
                        ge_l,
                        "HPGeCrystal",
                        dead_inst_l,
                        false,
                        copy_no,
                        false));
                } else {
                    check_pv(new G4PVPlacement(
                        nullptr,
                        G4ThreeVector(signs[k][0] * cr_off, signs[k][1] * cr_off, z_crys),
                        ge_l,
                        "HPGeCrystal",
                        cav_l,
                        false,
                        copy_no,
                        false));
                }
            }
        };

        int cid = 0;
        if (cfg_.hpge_n_perp >= 1) {
            // Clover 0 at +x, local -z pointing toward origin (-x) -> rotate +90 deg around Y
            auto* rot = new G4RotationMatrix();
            rot->rotateY(-90.0 * deg);
            place_clover(
                cid++,
                G4ThreeVector(cfg_.hpge_perp_face_dist_mm * mm + 0.5 * clen, 0, 0),
                rot);
        }
        if (cfg_.hpge_n_perp >= 2) {
            // Clover 1 at -x, local -z pointing toward origin (+x)
            auto* rot = new G4RotationMatrix();
            rot->rotateY(90.0 * deg);
            place_clover(
                cid++,
                G4ThreeVector(-(cfg_.hpge_perp_face_dist_mm * mm + 0.5 * clen), 0, 0),
                rot);
        }
        if (cfg_.hpge_include_collinear) {
            // Clover at +z, local -z already faces origin
            place_clover(
                cid++,
                G4ThreeVector(0, 0, cfg_.hpge_collinear_face_dist_mm * mm + 0.5 * clen),
                nullptr);
        }

        return phys_world;
    }

private:
    EnigmaConfig cfg_;
    bool has_overlap_ = false;
    std::string overlap_volume_;
};

class EnigmaPrimaryGenerator : public G4VUserPrimaryGeneratorAction {
public:
    explicit EnigmaPrimaryGenerator(const EnigmaConfig& cfg) : cfg_(cfg) {
        gun_ = new G4ParticleGun(1);
    }
    ~EnigmaPrimaryGenerator() override { delete gun_; }

    void GeneratePrimaries(G4Event* event) override {
        double x = 0.0, y = 0.0, z = 0.0;
        if (cfg_.mode != "benchmark_vacuum" && cfg_.mode != "benchmark_slab" && cfg_.spot_sigma_mm > 0.0) {
            x = G4RandGauss::shoot(0.0, cfg_.spot_sigma_mm) * mm;
            y = G4RandGauss::shoot(0.0, cfg_.spot_sigma_mm) * mm;
        }
        gun_->SetParticlePosition(G4ThreeVector(x, y, z));

        if (cfg_.mode == "benchmark_slab") {
            gun_->SetParticleDefinition(G4Gamma::GammaDefinition());
            gun_->SetParticleEnergy(cfg_.gamma_energy_kev * keV);
            gun_->SetParticleMomentumDirection(G4ThreeVector(1.0, 0.0, 0.0));
            gun_->GeneratePrimaryVertex(event);
            return;
        }

        auto rand_iso = []() {
            const double cos_t = 2.0 * G4UniformRand() - 1.0;
            const double sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
            const double phi = twopi * G4UniformRand();
            return G4ThreeVector(sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t);
        };

        // Gamma primary
        gun_->SetParticleDefinition(G4Gamma::GammaDefinition());
        gun_->SetParticleEnergy(cfg_.gamma_energy_kev * keV);
        gun_->SetParticleMomentumDirection(rand_iso());
        gun_->GeneratePrimaryVertex(event);

        // Coupled beta primary for beta-gamma coincidence & spin-polarized asymmetry mode
        if (cfg_.mode == "beta_gamma") {
            // Sample simplified allowed beta spectrum P(E) ~ u * (1 - u)^2 via rejection
            double u = 0.5;
            for (int tries = 0; tries < 50; ++tries) {
                double cand = G4UniformRand();
                double pdf = cand * (1.0 - cand) * (1.0 - cand);
                if (G4UniformRand() * (4.0 / 27.0) <= pdf) {
                    u = cand;
                    break;
                }
            }
            const double e_beta = std::max(10.0, u * cfg_.beta_endpoint_kev);

            // Exact inverse-CDF sampling of W(theta) = 1 + AP * cos(theta)
            const double ap = std::clamp(cfg_.beta_asymmetry_ap, -1.0, 1.0);
            const double u_ang = G4UniformRand();
            double cos_t = 2.0 * u_ang - 1.0;
            if (std::abs(ap) > 1e-9) {
                const double disc = std::max(0.0, 1.0 + ap * ap + 2.0 * ap * (2.0 * u_ang - 1.0));
                cos_t = std::clamp((-1.0 + std::sqrt(disc)) / ap, -1.0, 1.0);
            }
            const double sin_t = std::sqrt(std::max(0.0, 1.0 - cos_t * cos_t));
            const double phi = twopi * G4UniformRand();

            gun_->SetParticleDefinition(G4Electron::ElectronDefinition());
            gun_->SetParticleEnergy(e_beta * keV);
            gun_->SetParticleMomentumDirection(
                G4ThreeVector(sin_t * std::cos(phi), sin_t * std::sin(phi), cos_t));
            gun_->GeneratePrimaryVertex(event);
        }
    }

private:
    EnigmaConfig cfg_;
    G4ParticleGun* gun_ = nullptr;
};

class EnigmaRunAction : public G4UserRunAction {
public:
    explicit EnigmaRunAction(const EnigmaConfig& cfg) : cfg_(cfg) {
        auto* am = G4AccumulableManager::Instance();
        am->Register(beta_hits_);
        am->Register(beta_up_hits_);
        am->Register(beta_down_hits_);
        am->Register(gamma_singles_peak_);
        am->Register(gamma_addback_peak_);
        am->Register(coinc_singles_);
        am->Register(coinc_addback_);
        am->Register(vac_hits_);
        am->Register(slab_unscattered_);
        for (int i = 0; i < 3; ++i) am->Register(clover_addback_[i]);
    }

    void BeginOfRunAction(const G4Run*) override {
        G4AccumulableManager::Instance()->Reset();
    }
    void EndOfRunAction(const G4Run*) override {
        G4AccumulableManager::Instance()->Merge();
    }

    void record_event(
        double edep_beta_up_kev,
        double edep_beta_down_kev,
        const std::array<double, 12>& edep_ge_kev,
        bool hit_vac_det,
        bool hit_slab_unscattered) {
        const bool up_trig = (edep_beta_up_kev >= cfg_.beta_threshold_kev);
        const bool down_trig = (edep_beta_down_kev >= cfg_.beta_threshold_kev);
        const bool beta_trig = up_trig || down_trig;
        if (up_trig) beta_up_hits_ += 1;
        if (down_trig) beta_down_hits_ += 1;
        if (beta_trig) beta_hits_ += 1;
        if (hit_vac_det) vac_hits_ += 1;
        if (hit_slab_unscattered) slab_unscattered_ += 1;

        const double e_lo = cfg_.gamma_energy_kev - cfg_.hpge_energy_window_kev;
        const double e_hi = cfg_.gamma_energy_kev + cfg_.hpge_energy_window_kev;

        bool any_single = false;
        bool any_addback = false;
        for (int c = 0; c < 3; ++c) {
            double c_sum = 0.0;
            for (int k = 0; k < 4; ++k) {
                const double e = edep_ge_kev[c * 4 + k];
                c_sum += e;
                if (e >= e_lo && e <= e_hi) any_single = true;
            }
            if (c_sum >= e_lo && c_sum <= e_hi) {
                any_addback = true;
                clover_addback_[c] += 1;
            }
        }
        if (any_single) gamma_singles_peak_ += 1;
        if (any_addback) gamma_addback_peak_ += 1;
        if (beta_trig && any_single) coinc_singles_ += 1;
        if (beta_trig && any_addback) coinc_addback_ += 1;
    }

    int beta_hits() const { return beta_hits_.GetValue(); }
    int beta_up_hits() const { return beta_up_hits_.GetValue(); }
    int beta_down_hits() const { return beta_down_hits_.GetValue(); }
    int gamma_singles_peak() const { return gamma_singles_peak_.GetValue(); }
    int gamma_addback_peak() const { return gamma_addback_peak_.GetValue(); }
    int coinc_singles() const { return coinc_singles_.GetValue(); }
    int coinc_addback() const { return coinc_addback_.GetValue(); }
    int vac_hits() const { return vac_hits_.GetValue(); }
    int slab_unscattered() const { return slab_unscattered_.GetValue(); }
    int clover_addback(int i) const { return clover_addback_[i].GetValue(); }

private:
    EnigmaConfig cfg_;
    G4Accumulable<G4int> beta_hits_{0};
    G4Accumulable<G4int> beta_up_hits_{0};
    G4Accumulable<G4int> beta_down_hits_{0};
    G4Accumulable<G4int> gamma_singles_peak_{0};
    G4Accumulable<G4int> gamma_addback_peak_{0};
    G4Accumulable<G4int> coinc_singles_{0};
    G4Accumulable<G4int> coinc_addback_{0};
    G4Accumulable<G4int> vac_hits_{0};
    G4Accumulable<G4int> slab_unscattered_{0};
    std::array<G4Accumulable<G4int>, 3> clover_addback_{
        G4Accumulable<G4int>{0}, G4Accumulable<G4int>{0}, G4Accumulable<G4int>{0}};
};

class EnigmaEventAction : public G4UserEventAction {
public:
    explicit EnigmaEventAction(EnigmaRunAction* run_act) : run_act_(run_act) {}

    void BeginOfEventAction(const G4Event*) override {
        edep_beta_up_kev_ = 0.0;
        edep_beta_down_kev_ = 0.0;
        edep_ge_kev_.fill(0.0);
        hit_vac_det_ = false;
        hit_slab_unscattered_ = false;
    }

    void EndOfEventAction(const G4Event*) override {
        run_act_->record_event(
            edep_beta_up_kev_, edep_beta_down_kev_, edep_ge_kev_, hit_vac_det_, hit_slab_unscattered_);
    }

    void add_beta_up_edep(double kev) { edep_beta_up_kev_ += kev; }
    void add_beta_down_edep(double kev) { edep_beta_down_kev_ += kev; }
    void add_ge_edep(int idx, double kev) {
        if (idx >= 0 && idx < 12) edep_ge_kev_[idx] += kev;
    }
    void mark_vac_hit() { hit_vac_det_ = true; }
    void mark_slab_unscattered() { hit_slab_unscattered_ = true; }

private:
    EnigmaRunAction* run_act_;
    double edep_beta_up_kev_ = 0.0;
    double edep_beta_down_kev_ = 0.0;
    std::array<double, 12> edep_ge_kev_{};
    bool hit_vac_det_ = false;
    bool hit_slab_unscattered_ = false;
};

class EnigmaSteppingAction : public G4UserSteppingAction {
public:
    EnigmaSteppingAction(EnigmaEventAction* ev_act, const EnigmaConfig& cfg)
        : ev_act_(ev_act), cfg_(cfg) {}

    void UserSteppingAction(const G4Step* step) override {
        // Guard against low-energy electrons emitted near theta=90 deg spiraling indefinitely in vacuum
        if (step->GetTrack()->GetCurrentStepNumber() > 2000) {
            step->GetTrack()->SetTrackStatus(fStopAndKill);
            return;
        }
        auto* pre = step->GetPreStepPoint();
        auto* pv = pre->GetPhysicalVolume();
        if (!pv) return;
        const std::string& name = pv->GetName();

        if (cfg_.mode == "benchmark_vacuum") {
            if (name == "BetaDown" && step->GetTrack()->GetTrackID() == 1) {
                ev_act_->mark_vac_hit();
                step->GetTrack()->SetTrackStatus(fStopAndKill);
            }
            return;
        }
        if (cfg_.mode == "benchmark_slab") {
            if (name == "SlabScorer" && step->GetTrack()->GetTrackID() == 1) {
                const double e_kev = pre->GetKineticEnergy() / keV;
                if (std::abs(e_kev - cfg_.gamma_energy_kev) < 0.5) {
                    ev_act_->mark_slab_unscattered();
                }
                step->GetTrack()->SetTrackStatus(fStopAndKill);
            }
            return;
        }

        const double edep_kev = step->GetTotalEnergyDeposit() / keV;
        if (edep_kev <= 0.0) return;

        if (name == "BetaUp") {
            ev_act_->add_beta_up_edep(edep_kev);
        } else if (name == "BetaDown") {
            ev_act_->add_beta_down_edep(edep_kev);
        } else if (name == "HPGeCrystal") {
            ev_act_->add_ge_edep(pv->GetCopyNo(), edep_kev);
        }
    }

private:
    EnigmaEventAction* ev_act_;
    EnigmaConfig cfg_;
};

class EnigmaActionInitialization : public G4VUserActionInitialization {
public:
    explicit EnigmaActionInitialization(const EnigmaConfig& cfg) : cfg_(cfg) {}

    void BuildForMaster() const override {
        SetUserAction(new EnigmaRunAction(cfg_));
    }

    void Build() const override {
        SetUserAction(new EnigmaPrimaryGenerator(cfg_));
        auto* run_act = new EnigmaRunAction(cfg_);
        SetUserAction(run_act);
        auto* ev_act = new EnigmaEventAction(run_act);
        SetUserAction(ev_act);
        SetUserAction(new EnigmaSteppingAction(ev_act, cfg_));
    }

private:
    EnigmaConfig cfg_;
};

int main(int argc, char** argv) {
    std::string cfg_path;
    std::string out_path;
    int threads_override = -1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--config" && i + 1 < argc) cfg_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads_override = std::stoi(argv[++i]);
    }
    if (cfg_path.empty() || out_path.empty()) {
        std::cerr << "Usage: enigma_g4 --config <cfg> --out <json> [--threads N]\n";
        return 1;
    }

    EnigmaConfig cfg = parse_config(cfg_path);
    if (threads_override > 0) cfg.n_threads = threads_override;

    G4Random::setTheEngine(new CLHEP::MTwistEngine);
    G4Random::setTheSeed(cfg.seed);

    auto* run_mgr = G4RunManagerFactory::CreateRunManager(G4RunManagerType::MT);
    run_mgr->SetNumberOfThreads(std::max(1, cfg.n_threads));
    run_mgr->SetVerboseLevel(0);

    auto* det = new EnigmaDetectorConstruction(cfg);
    run_mgr->SetUserInitialization(det);
    run_mgr->SetUserInitialization(new EnigmaPhysicsList());
    run_mgr->SetUserInitialization(new EnigmaActionInitialization(cfg));
    run_mgr->Initialize();

    if (det->has_overlap()) {
        std::cerr << "GEANT4_OVERLAP_DETECTED: " << det->overlap_volume() << "\n";
        delete run_mgr;
        return 2;
    }

    run_mgr->BeamOn(cfg.n_events);

    const auto* run_act = dynamic_cast<const EnigmaRunAction*>(run_mgr->GetUserRunAction());
    const double n = static_cast<double>(std::max(1, cfg.n_events));
    const double n_up = static_cast<double>(run_act->beta_up_hits());
    const double n_dn = static_cast<double>(run_act->beta_down_hits());
    const double asym = (n_up + n_dn > 0.0) ? ((n_dn - n_up) / (n_dn + n_up)) : 0.0;

    std::ofstream out(out_path);
    out << std::fixed << std::setprecision(6)
        << "{\n"
        << "  \"mode\": \"" << cfg.mode << "\",\n"
        << "  \"n_events\": " << cfg.n_events << ",\n"
        << "  \"n_threads\": " << cfg.n_threads << ",\n"
        << "  \"gamma_energy_kev\": " << cfg.gamma_energy_kev << ",\n"
        << "  \"beta_asymmetry_ap\": " << cfg.beta_asymmetry_ap << ",\n"
        << "  \"overlap_detected\": false,\n"
        << "  \"beta_hits\": " << run_act->beta_hits() << ",\n"
        << "  \"beta_up_hits\": " << run_act->beta_up_hits() << ",\n"
        << "  \"beta_down_hits\": " << run_act->beta_down_hits() << ",\n"
        << "  \"measured_asymmetry\": " << asym << ",\n"
        << "  \"beta_efficiency\": " << (run_act->beta_hits() / n) << ",\n"
        << "  \"gamma_singles_peak\": " << run_act->gamma_singles_peak() << ",\n"
        << "  \"gamma_singles_efficiency\": " << (run_act->gamma_singles_peak() / n) << ",\n"
        << "  \"gamma_addback_peak\": " << run_act->gamma_addback_peak() << ",\n"
        << "  \"gamma_addback_efficiency\": " << (run_act->gamma_addback_peak() / n) << ",\n"
        << "  \"coinc_singles\": " << run_act->coinc_singles() << ",\n"
        << "  \"coinc_singles_efficiency\": " << (run_act->coinc_singles() / n) << ",\n"
        << "  \"coinc_addback\": " << run_act->coinc_addback() << ",\n"
        << "  \"coinc_addback_efficiency\": " << (run_act->coinc_addback() / n) << ",\n"
        << "  \"clover_addback_efficiencies\": ["
        << (run_act->clover_addback(0) / n) << ", "
        << (run_act->clover_addback(1) / n) << ", "
        << (run_act->clover_addback(2) / n) << "],\n"
        << "  \"vac_hits\": " << run_act->vac_hits() << ",\n"
        << "  \"vac_hit_fraction\": " << (run_act->vac_hits() / n) << ",\n"
        << "  \"slab_unscattered\": " << run_act->slab_unscattered() << ",\n"
        << "  \"slab_transmission\": " << (run_act->slab_unscattered() / n) << "\n"
        << "}\n";

    delete run_mgr;
    return 0;
}
