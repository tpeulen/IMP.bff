/**
 * \file ProbeAccessibleVolumeBuilder.cpp
 * \brief Building an accessible volume without an IMP::Model: the array door,
 *        the lattice search behind it, and the PDB read.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */

#include <IMP/bff/internal/Text.h>
#include <IMP/bff/probe/ProbeAccessibleVolumeBuilder.h>

#include <IMP/bff/probe/DensityGrid.h>
#include <IMP/bff/probe/FPS.h>
#include <IMP/bff/probe/PathMap.h>
#include <IMP/bff/probe/OccupancyGrid.h>
#include <IMP/bff/fit/StripMask.h>
#include <IMP/bff/structure/VdwRadii.h>
#include <IMP/bff/internal/OutputView.h>
#include <IMP/bff/structure/TrajectoryIO.h>
#include <IMP/bff/internal/AVLatticeKernel.h>
#include <IMP/bff/internal/json.h>
#include <IMP/bff/probe/ProbePairSelection.h>
#include <IMP/bff/probe/ProbeNetworkSelection.h>
#include <IMP/bff/structure/Clustering.h>
#include <IMP/bff/fret/FRETNetwork.h>
#include <IMP/bff/fret/FRETNetworkSimulation.h>
#include <IMP/bff/spectroscopy/PhotophysicsCrosstalkMatrix.h>

#include <IMP/algebra/Vector3D.h>
#include <IMP/bff/util/IMPCompatibility.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <fstream>
#include <map>
#include <set>
#include <tuple>
#include <sstream>
#include <string>
#include <sys/stat.h>

IMPBFF_BEGIN_NAMESPACE


int av_link_search_stencil(const std::string &link_search) {
    if (link_search == "fps") return AV_SEARCH_STENCIL_FPS;
    if (link_search == "fast") return AV_SEARCH_STENCIL_FAST;
    IMP_THROW("AV: link_search must be \"fps\" (FPS's cube hop from every "
              "node, the default) or \"fast\" (the hop out of the seed only), "
              "not \"" << link_search << "\"", IMP::ValueException);
}

std::string av_default_link_search() {
    const char *e = std::getenv("IMP_BFF_AV_LINK_SEARCH");
    if (e == nullptr || *e == '\0') return AV_DEFAULT_LINK_SEARCH;
    const std::string v(e);
    if (v != "fps" && v != "fast") {
        IMP_THROW("IMP_BFF_AV_LINK_SEARCH must be \"fps\" or \"fast\", not \""
                          << v << "\"",
                  IMP::ValueException);
    }
    return v;
}

int av_default_search_stencil() {
    return av_link_search_stencil(av_default_link_search());
}

std::string av_link_search_name(int search_stencil) {
    return search_stencil == AV_SEARCH_STENCIL_FPS ? "fps" : "fast";
}

namespace avb {

using internal::upper;

const double DEFAULT_VDW = 1.70;


const std::map<std::string, int>& element_numbers() {
    static std::map<std::string, int> table;
    if (table.empty()) {
        table["H"] = 1;   table["HE"] = 2;  table["LI"] = 3;  table["BE"] = 4;
        table["B"] = 5;   table["C"] = 6;   table["N"] = 7;   table["O"] = 8;
        table["F"] = 9;   table["MG"] = 12; table["SI"] = 14; table["P"] = 15;
        table["S"] = 16;  table["CL"] = 17; table["K"] = 19;  table["CA"] = 20;
        table["FE"] = 26; table["ZN"] = 30;
    }
    return table;
}

struct CacheKey {
    std::string path;
    long long mtime_ns, size;
    bool operator<(const CacheKey& o) const {
        if (path != o.path) return path < o.path;
        if (mtime_ns != o.mtime_ns) return mtime_ns < o.mtime_ns;
        return size < o.size;
    }
};

bool stat_key(const std::string& path, CacheKey* key) {
    struct stat info;
    if (stat(path.c_str(), &info) != 0) return false;
    key->path = path;
#ifdef __APPLE__
    key->mtime_ns = (long long) info.st_mtimespec.tv_sec * 1000000000LL +
                    info.st_mtimespec.tv_nsec;
#elif defined(_WIN32)
    // MSVC's stat carries seconds only; the cache key wants a coarse
    // timestamp, not a clock.
    key->mtime_ns = (long long) info.st_mtime * 1000000000LL;
#else
    key->mtime_ns = (long long) info.st_mtim.tv_sec * 1000000000LL +
                    info.st_mtim.tv_nsec;
#endif
    key->size = (long long) info.st_size;
    return true;
}

//! What was read from the last few files, so that a file is read once for all
//! of its positions and a trajectory's frames do not pile up.
template <typename T>
class RecentFiles {
    typedef std::pair<CacheKey, std::shared_ptr<const T> > Entry;
    std::vector<Entry> kept_;   // the most recent last
    std::mutex mutex_;

public:
    //! What `read(path)` gives, or gave for this path, time and size.
    template <typename Read>
    std::shared_ptr<const T> get(const std::string& path, const Read& read) {
        const std::size_t most = 8;
        CacheKey key;
        if (!stat_key(path, &key)) return std::make_shared<const T>(read(path));
        std::lock_guard<std::mutex> lock(mutex_);
        for (std::size_t i = 0; i < kept_.size(); ++i) {
            if (kept_[i].first < key || key < kept_[i].first) continue;
            std::rotate(kept_.begin() + static_cast<std::ptrdiff_t>(i),
                        kept_.begin() + static_cast<std::ptrdiff_t>(i) + 1, kept_.end());
            return kept_.back().second;
        }
        const std::shared_ptr<const T> value = std::make_shared<const T>(read(path));
        if (kept_.size() >= most) kept_.erase(kept_.begin());
        kept_.push_back(Entry(key, value));
        return value;
    }
};

std::vector<PDBAtomRecord> parse_pdb_stream(std::istream& in, const std::string& path,
                                            bool first_model_only) {
    const std::map<int, double> radii = vdw_radii();
    const std::map<std::string, int>& numbers = element_numbers();

    std::vector<PDBAtomRecord> rows;
    std::string line;
    int model_records = 0;
    while (std::getline(in, line)) {
        const bool begins = line.compare(0, 6, "MODEL ") == 0;
        // The end of the first model, also where a file leaves ENDMDL out.
        if (first_model_only && !rows.empty() &&
            (line.compare(0, 6, "ENDMDL") == 0 || (begins && model_records > 0))) {
            break;
        }
        if (begins) {
            ++model_records;
            continue;
        }
        if (line.compare(0, 6, "ATOM  ") != 0 &&
            line.compare(0, 6, "HETATM") != 0) {
            continue;
        }
        if (line.size() < 54) continue;
        PDBAtomRecord row;
        row.hetatm = line.compare(0, 6, "HETATM") == 0;
        row.alt_loc = internal::trimmed(line.substr(16, 1));
        row.model = model_records;
        const std::string res = internal::trimmed(line.substr(22, 4));
        char* end = 0;
        row.resseq = static_cast<int>(std::strtol(res.c_str(), &end, 10));
        if (end == res.c_str() || *end != '\0') continue;
        const std::string xs = internal::trimmed(line.substr(30, 8));
        const std::string ys = internal::trimmed(line.substr(38, 8));
        const std::string zs = internal::trimmed(line.substr(46, 8));
        row.x = std::strtod(xs.c_str(), &end); if (*end != '\0') continue;
        row.y = std::strtod(ys.c_str(), &end); if (*end != '\0') continue;
        row.z = std::strtod(zs.c_str(), &end); if (*end != '\0') continue;
        row.chain = internal::trimmed(line.substr(21, 1));
        row.insertion_code = internal::trimmed(line.substr(26, 1));
        {
            const std::string occ = internal::trimmed(line.substr(54, 6));
            char* occ_end = 0;
            const double value = std::strtod(occ.c_str(), &occ_end);
            if (!occ.empty() && *occ_end == '\0') row.occupancy = value;
        }
        row.atom_name = internal::trimmed(line.substr(12, 4));
        row.res_name = internal::trimmed(line.substr(17, 3));
        // An optional B-factor must not discard an otherwise valid atom.
        if (line.size() > 60) {
            const std::string factor = internal::trimmed(line.substr(60, 6));
            char* factor_end = 0;
            const double value = std::strtod(factor.c_str(), &factor_end);
            if (factor_end != factor.c_str() && *factor_end == '\0') {
                row.bfactor = value;
            }
        }
        // The serial is what CONECT records refer to. A record whose serial
        // does not parse keeps 0 rather than being dropped: the coordinates are
        // what most callers want, and only the bond reader needs the serial.
        const std::string serial = internal::trimmed(line.substr(6, 5));
        char* serial_end = 0;
        const long value = std::strtol(serial.c_str(), &serial_end, 10);
        if (serial_end != serial.c_str() && *serial_end == '\0') {
            row.serial = static_cast<int>(value);
        }

        row.element = element_symbol_from_pdb_line(line);
        std::map<std::string, int>::const_iterator n = numbers.find(row.element);
        const int atomic_number = n == numbers.end() ? 0 : n->second;
        std::map<int, double>::const_iterator r = radii.find(atomic_number);
        row.vdw_radius = r == radii.end() ? DEFAULT_VDW : r->second;
        rows.push_back(row);
    }
    if (rows.empty()) {
        IMP_THROW("No ATOM/HETATM coordinates found in '" << path << "'",
                  IOException);
    }
    return rows;
}

template <bool first_model_only>
std::vector<PDBAtomRecord> parse_pdb(const std::string& path) {
    std::ifstream in(path.c_str());
    if (!in) IMP_THROW("cannot open " << path, IOException);
    return parse_pdb_stream(in, path, first_model_only);
}

}  // namespace avb

std::map<int, double> vdw_radii() {
    std::map<int, double> out;
    out[1] = 1.20;  out[2] = 1.40;  out[3] = 1.82;  out[4] = 1.53;
    out[5] = 1.92;  out[6] = 1.70;  out[7] = 1.55;  out[8] = 1.52;
    out[9] = 1.47;  out[12] = 1.73; out[14] = 2.10; out[15] = 1.80;
    out[16] = 1.80; out[17] = 1.75; out[19] = 2.27; out[20] = 1.97;
    out[26] = 1.56; out[30] = 1.39;
    return out;
}

double vdw_radius(const std::string& element) {
    const std::map<std::string, int>& numbers = avb::element_numbers();
    const std::string symbol = avb::upper(internal::trimmed(element));
    std::map<std::string, int>::const_iterator n = numbers.find(symbol);
    if (n == numbers.end()) return 1.7;
    const std::map<int, double> radii = vdw_radii();
    std::map<int, double>::const_iterator r = radii.find(n->second);
    return r == radii.end() ? 1.7 : r->second;
}

std::string element_symbol_from_pdb_line(const std::string& line) {
    if (line.size() >= 78) {
        const std::string symbol = avb::upper(internal::trimmed(line.substr(76, 2)));
        if (!symbol.empty()) return symbol;
    }
    if (line.size() < 16) return std::string();

    std::string name_field = avb::upper(line.substr(12, 4));
    while (name_field.size() < 4) name_field += ' ';

    const std::map<std::string, int>& numbers = avb::element_numbers();
    const std::string candidate = internal::trimmed(name_field.substr(0, 2));
    bool tail_has_digit = false;
    for (std::size_t i = 2; i < name_field.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(name_field[i]))) {
            tail_has_digit = true;
            break;
        }
    }
    if (candidate.size() == 2 && numbers.count(candidate) && !tail_has_digit) {
        return candidate;
    }

    std::string letters;
    for (std::size_t i = 0; i < name_field.size(); ++i) {
        if (std::isalpha(static_cast<unsigned char>(name_field[i]))) {
            letters += name_field[i];
        }
    }
    const std::string one = letters.substr(0, 1);
    const std::string two = letters.substr(0, std::min<std::size_t>(2, letters.size()));
    // Left-padding a two-letter element (" ZN ") breaks the column rule, but
    // where the strict reading is not an element at all, take the pair.
    if (!numbers.count(one) && two.size() == 2 && numbers.count(two)) return two;
    return one;
}

std::vector<PDBAtomRecord> read_pdb_records(const std::string& pdb_path,
                                            bool first_model_only) {
    static avb::RecentFiles<std::vector<PDBAtomRecord> > first, all;
    return first_model_only ? *first.get(pdb_path, avb::parse_pdb<true>)
                            : *all.get(pdb_path, avb::parse_pdb<false>);
}

namespace {
bool is_solvent_residue(const std::string& res_name) {
    return res_name == "HOH" || res_name == "DOD" || res_name == "WAT" ||
           res_name == "H2O" || res_name == "SOL" || res_name == "TIP" ||
           res_name == "SPC";
}

//! What a stripped residue keeps: its backbone, the hydrogens on it, the Cbeta.
bool is_kept_at_a_labelled_residue(const std::string& atom_name) {
    static const char* const keep[] = {"N",  "CA", "C",   "O",   "OXT", "CB", "H",
                                       "H1", "H2", "H3",  "HA",  "HA2", "HA3"};
    for (const char* k : keep)
        if (atom_name == k) return true;
    return false;
}
}  // namespace

std::vector<PDBAtomRecord> labelling_site_obstacles(
        const std::vector<PDBAtomRecord>& rows, const std::string& chain, int resseq,
        const std::string& insertion_code) {
    // One alternate location per atom: the best occupancy, the first on a tie.
    typedef std::tuple<std::string, int, std::string, std::string> AtomKey;
    std::map<AtomKey, std::size_t> best;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const PDBAtomRecord& r = rows[i];
        if (r.model > 1 || r.alt_loc.empty()) continue;
        const AtomKey key(r.chain, r.resseq, r.insertion_code, r.atom_name);
        std::map<AtomKey, std::size_t>::iterator it = best.find(key);
        if (it == best.end()) best[key] = i;
        else if (r.occupancy > rows[it->second].occupancy) it->second = i;
    }
    std::vector<PDBAtomRecord> out;
    out.reserve(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const PDBAtomRecord& r = rows[i];
        if (r.model > 1 || is_solvent_residue(r.res_name)) continue;
        if (!r.alt_loc.empty() &&
            best[AtomKey(r.chain, r.resseq, r.insertion_code, r.atom_name)] != i)
            continue;
        const bool at_site = r.resseq == resseq && (chain.empty() || r.chain == chain) &&
                             r.insertion_code == insertion_code;
        if (at_site && !is_kept_at_a_labelled_residue(r.atom_name)) continue;
        out.push_back(r);
    }
    return out;
}

void load_structure_with_vdw(const std::string& pdb_path, double** out_view,
                             int* n_out_view, double radius_scale) {
    if (!(radius_scale > 0.0)) {
        IMP_THROW("load_structure_with_vdw: radius_scale must be positive, got "
                  << radius_scale, IMP::ValueException);
    }
    const std::vector<PDBAtomRecord> rows = read_pdb_records(pdb_path);
    double* out = internal::new_double_view(rows.size() * 4, out_view, n_out_view);
    if (out == NULL) return;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        out[i * 4 + 0] = rows[i].x;
        out[i * 4 + 1] = rows[i].y;
        out[i * 4 + 2] = rows[i].z;
        // IMP's radius for this residue and atom name, times the one scale:
        // the AV's obstacle set, the same at every door.
        out[i * 4 + 3] =
                imp_atom_radius(rows[i].res_name, rows[i].atom_name) * radius_scale;
    }
}

void get_attachment_point(const std::string& pdb_path, const std::string& chain,
                           int resseq, const std::string& atom_name,
                           double** out_view, int* n_out_view,
                           const std::string& insertion_code) {
    const std::vector<PDBAtomRecord> rows = read_pdb_records(pdb_path);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].resseq != resseq || rows[i].insertion_code != insertion_code ||
            rows[i].atom_name != atom_name)
            continue;
        if (!chain.empty() && rows[i].chain != chain) continue;
        double* out = internal::new_double_view(3, out_view, n_out_view);
        if (out == NULL) return;
        out[0] = rows[i].x;
        out[1] = rows[i].y;
        out[2] = rows[i].z;
        return;
    }
    // A miss stays a miss: a positional guess yields a plausible and entirely
    // wrong volume.
    internal::new_double_view(0, out_view, n_out_view);
}


/* The accessible-volume search over spheres: the decorator's lattice path
   (ProbeAccessibleVolumeDecorator::resample_lattice_*), straight through, with none of the per-handle
   caching -- the window, the two occupancy rasters, the attachment-atom
   subtraction, the bounded search, the dye-radius carve, the contact
   weighting, and the read-out. Every step calls the same PathMap and
   OccupancyGrid entry points the decorator calls, in the same order, so the
   two doors compute the same volume; the array-door records in
   test/test_density_grid.py pin that. */
namespace {

//! The lattice search itself: the map every read-out below is taken from.
/*! Split out of get_av_lattice() so that the accessible volume and the
    linker path lengths (#get_linker_path_lengths, LabelLib's
    `minLinkerLength`) are two read-outs of one search rather than two
    searches. */
//! What run_lattice_search() keeps between volumes on one thread.
struct LatticeScratch {
    IMP::Pointer<PathMap> map;
    IMP::Pointer<OccupancyGrid> occ1;
    std::vector<IMP::Pointer<OccupancyGrid> > occ_dye;
    int n = -1, stencil = -1;
    double h = -1.0, extra1 = -1.0;
    std::vector<double> dye;
    std::vector<int32_t> counts;
    std::vector<std::vector<int32_t> > more;
    // the structure's rasters (whole extent), for every volume of it
    IMP::Pointer<OccupancyGrid> s_occ1;
    std::vector<IMP::Pointer<OccupancyGrid> > s_occ_dye;
    std::uint64_t s_key = 0;
    double s_h = -1.0, s_extra1 = -1.0;
    std::vector<double> s_dye;
};

//! FNV-1a over the obstacles that block (radius > 0): which structure this is.
std::uint64_t lattice_structure_key(const std::vector<IMP::algebra::Vector4D>& spheres) {
    std::uint64_t h = 1469598103934665603ULL;
    std::uint64_t n = 0;
    for (const IMP::algebra::Vector4D &v : spheres) {
        if (!(v[3] > 0.0)) continue;
        for (int k = 0; k < 4; ++k) {
            const double d = v[k];
            unsigned char b[sizeof(double)];
            std::memcpy(b, &d, sizeof(double));
            for (unsigned char c : b) { h ^= c; h *= 1099511628211ULL; }
        }
        ++n;
    }
    return h ^ n;
}

//! Whole-structure rasters up to this many voxels each (256 MB of counts);
//! beyond, the volume's own window is rasterised.
const long LATTICE_STRUCTURE_RASTER_MAX = 64L * 1024 * 1024;
//! One per thread, never destroyed: freeing IMP objects during static
//! destruction at exit is not safe, and the memory is the point.
LatticeScratch &lattice_scratch() {
    static thread_local LatticeScratch *s = new LatticeScratch();
    return *s;
}

IMP::Pointer<PathMap> run_lattice_search(
        const std::vector<IMP::algebra::Vector4D>& spheres,
        const IMP::algebra::Vector3D& source, double source_radius,
        double linker_length, double linker_width,
        double r1, double r2, double r3, double h,
        double allowed_sphere_radius, int search_stencil,
        double contact_volume_thickness,
        double contact_volume_trapped_fraction, bool chain_weighting = false) {
    // 0 names no search: the process default (IMP_BFF_AV_LINK_SEARCH, else "fast")
    if (search_stencil == 0) search_stencil = av_default_search_stencil();
    // the effective parameters, as ProbeAccessibleVolumeDecorator::get_effective_* derive them
    const double ll = linker_length;   // stencil compensation is opt-in and off
    const double allowed = allowed_sphere_radius >= 0.0
            ? allowed_sphere_radius
            : av_derived_allowed_sphere_radius(linker_width);
    std::vector<double> dye_radii;
    dye_radii.push_back(r1);
    if (r2 > 0.0) dye_radii.push_back(r2);
    if (r3 > 0.0) dye_radii.push_back(r3);

    // 0. the window, and the header anchored on it (ProbeAccessibleVolumeDecorator::create_path_map_header)
    int k0[3]; int n;
    lattice_window(source, ll, h, k0, n);
    PathMapHeader header(ll, h);
    header.update_map_dimensions(n, n, n);
    if (search_stencil == 26) {
        header.set_neighbor_radius(std::sqrt(3.0) + 1e-6);
    } else if (search_stencil == 74) {
        header.set_neighbor_radius(std::sqrt(6.0) + 1e-6);
    }
    const IMP::algebra::Vector3D grid_origin(k0[0] * h, k0[1] * h, k0[2] * h);
    header.set_path_origin(source, grid_origin);
    // The map and the rasters are reused from the last volume this thread
    // built when the window has the same size and the search the same
    // parameters: building and freeing a few MB per volume (allocation, page
    // release) was a tenth of get_av (2026-12-01). Every array a search
    // reads is set again below, so the volume is the same as from new ones.
    const double extra1 = linker_width * 0.5;
    LatticeScratch &sc = lattice_scratch();
    const bool same = sc.map && sc.n == n && sc.h == h && sc.extra1 == extra1 &&
                      sc.stencil == search_stencil && sc.dye == dye_radii;
    if (!same) {
        IMP_NEW(PathMap, fresh, (header, "PathMap%1%"));
        if (search_stencil == 26 || search_stencil == 74) fresh->set_symmetric_stencil(true);
        if (search_stencil == AV_SEARCH_STENCIL_FPS) fresh->set_cube_stencil(AV_DEFAULT_LINK_SEARCH_NODES);
        fresh->set_euclidean_search(false);
        sc.map = fresh;
        sc.occ1 = nullptr;          // the window rasters belong to these parameters
        sc.occ_dye.clear();
        sc.n = n; sc.h = h; sc.extra1 = extra1; sc.stencil = search_stencil; sc.dye = dye_radii;
    } else {
        sc.map->set_path_map_header(header);
    }
    IMP::Pointer<PathMap> map = sc.map;
    map->set_origin_fast(grid_origin);
    // set for every volume: the map is the last volume's
    map->set_linker_weighting(chain_weighting ? linker_weighting(linker_length)
                                              : LinkerWeighting());

    // 1. the two occupancy rasters: half the linker width, and the dye radius.
    // Grid-aligned: the counts on the absolute lattice do not depend on the
    // window, so one raster of the whole structure serves every volume of it
    // (the next position, the next pair) -- a window is read out of it. The
    // structure is recognised by its obstacles; a new structure, spacing or
    // radius rasterises afresh. Exact: a cell's count is the same however
    // large the raster around it (2026-12-01: half of a volume's time was its
    // own raster).
    std::shared_ptr<const std::vector<IMP::algebra::Vector4D> > snap =
            std::make_shared<const std::vector<IMP::algebra::Vector4D> >(spheres);
    const std::uint64_t key = lattice_structure_key(spheres);
    const bool same_structure = sc.s_occ1 && sc.s_key == key && sc.s_h == h &&
                                sc.s_extra1 == extra1 && sc.s_dye == dye_radii;
    if (!same_structure) {
        sc.s_occ1 = nullptr;
        sc.s_occ_dye.clear();
        IMP::Pointer<OccupancyGrid> o1 = new OccupancyGrid(h, extra1, snap);
        o1->set_was_used(true);
        o1->update(true);   // extent: the reach of every atom
        if (o1->get_number_of_voxels() <= LATTICE_STRUCTURE_RASTER_MAX) {
            sc.s_occ1 = o1;
            for (std::size_t i = 0; i < dye_radii.size(); ++i) {
                IMP::Pointer<OccupancyGrid> o = new OccupancyGrid(h, dye_radii[i], snap);
                o->set_was_used(true);
                o->update(true);
                sc.s_occ_dye.push_back(o);
            }
            sc.s_key = key; sc.s_h = h; sc.s_extra1 = extra1; sc.s_dye = dye_radii;
        }
    }
    OccupancyGrid *occ1 = nullptr;
    std::vector<OccupancyGrid*> occ_dye;
    if (sc.s_occ1) {
        occ1 = sc.s_occ1;
        for (auto &o : sc.s_occ_dye) occ_dye.push_back(o);
    } else {
        // a structure too large to rasterise whole: this volume's window
        if (!sc.occ1) {
            sc.occ1 = new OccupancyGrid(h, extra1, snap);
            sc.occ1->set_was_used(true);
            for (std::size_t i = 0; i < dye_radii.size(); ++i) {
                IMP::Pointer<OccupancyGrid> o = new OccupancyGrid(h, dye_radii[i], snap);
                o->set_was_used(true);
                sc.occ_dye.push_back(o);
            }
        }
        occ1 = sc.occ1;
        for (auto &o : sc.occ_dye) occ_dye.push_back(o);
        // only counts inside the linker sphere are read (beyond it the search
        // blocks every cell; the carve reads reached cells); the contact
        // volume also reads cells within its thickness of them (1e-3 A: the
        // search places cells in float, the raster in double)
        const bool acv = contact_volume_thickness > 0.0 && contact_volume_trapped_fraction >= 0.0;
        const double clip = ll + (acv ? contact_volume_thickness + 2.0 * h : 0.0) + 1e-3;
        occ1->set_clip_sphere(source, clip);
        for (OccupancyGrid *o : occ_dye) o->set_clip_sphere(source, clip);
        occ1->set_coordinate_snapshot(snap);
        occ1->request_full_raster();
        occ1->set_window(k0[0], k0[1], k0[2], n, n, n);
        occ1->update(true);
        for (OccupancyGrid *o : occ_dye) {
            o->set_coordinate_snapshot(snap);
            o->request_full_raster();
            o->set_window(k0[0], k0[1], k0[2], n, n, n);
            o->update(true);
        }
    }

    // 3. obstacles inflated by half the linker width, the attachment atom dropped
    const long nvox = map->get_number_of_voxels();
    std::vector<int32_t> &counts = sc.counts;
    counts.resize(nvox);
    occ1->read_window_counts(k0[0], k0[1], k0[2], n, n, n, counts.data());
    drop_source_obstruction(counts.data(), grid_origin, n, h, source,
                            source_radius, extra1);

    // 4./5./6. block beyond the linker length, open the allowed sphere, search
    const long source_idx = map->get_voxel_by_location(source);
    const float hf = static_cast<float>(h);
    const float llf = static_cast<float>(map->get_path_map_header().get_max_path_length());
    float bound = llf / hf;
    while (bound * hf < llf) bound = std::nextafter(bound, std::numeric_limits<float>::infinity());
    // the linker's first step, FPS's seed sphere (the clearance) and one hop
    // of LinkSearchNodes voxels from each seed, as the decorator takes it
    map->set_source_first_step(allowed, AV_DEFAULT_LINK_SEARCH_NODES);
    map->search_lattice(source_idx, bound, source, ll, allowed, counts.data());

    // 7. remove tiles closer to obstacles than the dye radius
    occ_dye[0]->read_window_counts(k0[0], k0[1], k0[2], n, n, n, counts.data());
    drop_source_obstruction(counts.data(), grid_origin, n, h, source,
                            source_radius, dye_radii[0]);
    if (dye_radii.size() <= 1) {
        map->carve_lattice(counts.data());
    } else {
        std::vector<std::vector<int32_t> > &more = sc.more;
        more.resize(dye_radii.size() - 1);
        for (std::vector<int32_t> &m : more) m.resize(nvox);
        std::vector<const int32_t*> src(dye_radii.size());
        src[0] = counts.data();
        for (std::size_t i = 1; i < dye_radii.size(); ++i) {
            occ_dye[i]->read_window_counts(k0[0], k0[1], k0[2], n, n, n, more[i - 1].data());
            drop_source_obstruction(more[i - 1].data(), grid_origin, n, h, source,
                                    source_radius, dye_radii[i]);
            src[i] = more[i - 1].data();
        }
        map->carve_lattice_fractional(src.data(), static_cast<int>(dye_radii.size()));
    }
    map->apply_contact_weighting(counts.data(), contact_volume_thickness,
                                 contact_volume_trapped_fraction);

    return map;
}

//! The caller's spheres, and where the linker is tied, for the array doors.
/*! The attachment site takes part as one of the obstacles when it coincides
    with an atom -- then its own radius is subtracted from the raster around
    it, as the decorator does for the attachment atom; otherwise it is a
    point with no size, which blocks nothing. This is exactly what the
    IMP::Model these doors used to build expressed with particles. */
IMP::algebra::Vector3D prepare_obstacles(
        double* atoms_xyzr, int n_atoms, const std::vector<double>& source_xyz,
        std::vector<IMP::algebra::Vector4D>* spheres, double* source_radius) {
    spheres->reserve(static_cast<std::size_t>(n_atoms) + 1);
    *source_radius = 0.0;
    bool source_is_atom = false;
    for (int i = 0; i < n_atoms; ++i) {
        const double* a = atoms_xyzr + static_cast<std::size_t>(i) * 4;
        spheres->push_back(IMP::algebra::Vector4D(a[0], a[1], a[2], a[3]));
        if (!source_is_atom &&
            std::fabs(a[0] - source_xyz[0]) < 1e-8 &&
            std::fabs(a[1] - source_xyz[1]) < 1e-8 &&
            std::fabs(a[2] - source_xyz[2]) < 1e-8) {
            source_is_atom = true;
            *source_radius = a[3];
        }
    }
    const IMP::algebra::Vector3D source(source_xyz[0], source_xyz[1], source_xyz[2]);
    if (!source_is_atom) {
        spheres->push_back(IMP::algebra::Vector4D(source[0], source[1], source[2], 0.0));
    }
    return source;
}

}  // namespace

ProbeAccessibleVolume get_av_lattice(
        const std::vector<IMP::algebra::Vector4D>& spheres,
        const IMP::algebra::Vector3D& source, double source_radius,
        double linker_length, double linker_width,
        double r1, double r2, double r3, double h,
        double allowed_sphere_radius, int search_stencil,
        double contact_volume_thickness,
        double contact_volume_trapped_fraction, bool chain_weighting) {
    IMP::Pointer<PathMap> map = run_lattice_search(spheres, source, source_radius, linker_length, linker_width,
                              r1, r2, r3, h, allowed_sphere_radius, search_stencil,
                              contact_volume_thickness, contact_volume_trapped_fraction,
                              chain_weighting);
    // the read-out: the density cube in (x, y, z) order, the cloud, the frame
    // -- straight from the search's arrays into what ProbeAccessibleVolume
    // keeps, and handed over without a copy (2026-12-01: the float cube, its
    // reordered double copy, the Vector4D list and the copies into the volume
    // were ~10 % of get_av; same values, same order)
    const GridHeader* gh = map->get_header();
    std::vector<double> density = map->get_accessible_density_xmajor(
            std::pair<float, float>(0.0f, (float) map->get_path_map_header().get_max_path_length()));
    std::vector<double> points = map->get_xyz_density_flat();
    std::vector<double> origin(3);
    origin[0] = gh->get_xorigin();
    origin[1] = gh->get_yorigin();
    origin[2] = gh->get_zorigin();
    std::vector<double> attachment(3);
    attachment[0] = source[0];
    attachment[1] = source[1];
    attachment[2] = source[2];
    return ProbeAccessibleVolume(std::move(points), std::move(density), origin, gh->get_spacing(), "", attachment);
}

DensityGrid* get_linker_path_lengths(
        double* atoms_xyzr, int n_atoms, int n_cols,
        const std::vector<double>& source_xyz,
        double linker_length, double linker_width, double dye_radius,
        double grid_resolution, double allowed_sphere_radius, int search_stencil) {
    if (n_cols != 4) {
        IMP_THROW("obstacles must be (N, 4) of x, y, z, radius, not (" << n_atoms
                          << ", " << n_cols << ")",
                  ValueException);
    }
    if (source_xyz.size() != 3) {
        IMP_THROW("the attachment point is three coordinates, not "
                          << source_xyz.size(),
                  ValueException);
    }
    std::vector<IMP::algebra::Vector4D> spheres;
    double source_radius = 0.0;
    const IMP::algebra::Vector3D source =
            prepare_obstacles(atoms_xyzr, n_atoms, source_xyz, &spheres, &source_radius);
    return get_linker_path_lengths(spheres, source, source_radius, linker_length,
                                   linker_width, dye_radius, grid_resolution,
                                   allowed_sphere_radius,
                                   search_stencil ? search_stencil : av_default_search_stencil());
}

DensityGrid* get_linker_path_lengths(
        const std::vector<IMP::algebra::Vector4D>& spheres,
        const IMP::algebra::Vector3D& source, double source_radius,
        double linker_length, double linker_width, double dye_radius, double h,
        double allowed_sphere_radius, int search_stencil) {
    IMP::Pointer<PathMap> map = run_lattice_search(
            spheres, source, source_radius, linker_length, linker_width,
            dye_radius, 0.0, 0.0, h, allowed_sphere_radius, search_stencil, 0.0, -1.0);
    const GridHeader* gh = map->get_header();
    const int nx = gh->get_nx(), ny = gh->get_ny(), nz = gh->get_nz();
    const std::vector<float> values = map->get_tile_values(
            PM_TILE_PATH_LENGTH,
            std::pair<double, double>(0.0, map->get_path_map_header().get_max_path_length()));
    IMP_NEW(DensityGrid, out, ("LinkerPathLengths%1%"));
    GridHeader* oh = out->get_header_writable();
    oh->set_spacing(gh->get_spacing());
    oh->update_map_dimensions(nx, ny, nz);
    out->resize(static_cast<long>(nx) * ny * nz);
    out->set_origin(IMP::algebra::Vector3D(gh->get_xorigin(), gh->get_yorigin(),
                                           gh->get_zorigin()));
    // (x, y, z) order, as the volume's density cube is written. A voxel the
    // linker cannot reach is negative, which is LabelLib's convention for the
    // same grid (minLinkerLength); the attachment voxel itself is a reached
    // voxel of length zero.
    const long source_idx = map->get_voxel_by_location(source);
    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                const std::size_t flat = static_cast<std::size_t>(iz) * ny * nx + iy * nx + ix;
                const std::size_t o = (static_cast<std::size_t>(ix) * ny + iy) * nz + iz;
                double v = -1.0;
                if (flat < values.size()) {
                    const double raw = values[flat];
                    v = raw > 0.0 ? raw
                        : (static_cast<long>(flat) == source_idx ? 0.0 : -1.0);
                }
                out->set_value(static_cast<long>(o), v);
            }
        }
    }
    out->set_was_used(true);
    return out.release();
}


ProbeAccessibleVolume get_av(double* atoms_xyzr, int n_atoms, int n_cols,
                            const std::vector<double>& source_xyz,
                            double linker_length, double linker_width,
                            double r1, double r2, double r3,
                            double grid_resolution,
                            double allowed_sphere_radius, int search_stencil,
                            bool lattice_on_source) {
    if (lattice_on_source && n_cols == 4 && source_xyz.size() == 3 &&
        grid_resolution > 0.0) {
        // Move everything by less than a voxel so that the attachment point
        // sits on a lattice node, search there, and move the volume back.
        // std::nearbyint rounds half to even, as numpy's rint does.
        const double h = grid_resolution;
        double shift[3];
        std::vector<double> source(3);
        for (int k = 0; k < 3; ++k) {
            shift[k] = source_xyz[k] - h * std::nearbyint(source_xyz[k] / h);
            source[k] = source_xyz[k] - shift[k];
        }
        std::vector<double> atoms(atoms_xyzr, atoms_xyzr + static_cast<std::size_t>(n_atoms) * 4);
        for (int i = 0; i < n_atoms; ++i)
            for (int k = 0; k < 3; ++k) atoms[static_cast<std::size_t>(i) * 4 + k] -= shift[k];
        const ProbeAccessibleVolume on_node =
                get_av(atoms.data(), n_atoms, 4, source, linker_length, linker_width, r1, r2,
                       r3, grid_resolution, allowed_sphere_radius, search_stencil, false);
        // The map keeps its voxel centres in single precision, a few 1e-6 A at
        // protein coordinates. Every centre here is a multiple of h, so it is
        // moved back as that: the lattice is on the attachment point exactly.
        std::vector<double> points = on_node.get_points_vector();
        for (std::size_t i = 0; i + 4 <= points.size(); i += 4)
            for (int k = 0; k < 3; ++k)
                points[i + k] = h * std::nearbyint(points[i + k] / h) + shift[k];
        std::vector<double> origin = on_node.get_grid_origin_vector();
        for (std::size_t k = 0; k < origin.size() && k < 3; ++k) origin[k] += shift[k];
        ProbeAccessibleVolume av(points, on_node.get_density_vector(), origin,
                                 on_node.get_grid_step(), "", source_xyz);
        std::map<std::string, std::string> params = on_node.get_params();
        params["lattice_on_source"] = "1";
        av.set_params(params);
        return av;
    }
    if (n_cols != 4) {
        IMP_THROW("obstacles must be (N, 4) of x, y, z, radius, not (" << n_atoms
                          << ", " << n_cols << ")",
                  ValueException);
    }
    if (source_xyz.size() != 3) {
        IMP_THROW("the attachment point is three coordinates, not "
                          << source_xyz.size(),
                  ValueException);
    }

    std::vector<IMP::algebra::Vector4D> spheres;
    double source_radius = 0.0;
    const IMP::algebra::Vector3D source =
            prepare_obstacles(atoms_xyzr, n_atoms, source_xyz, &spheres, &source_radius);

    ProbeAccessibleVolume av = get_av_lattice(
            spheres, source, source_radius, linker_length, linker_width,
            r1, r2, r3, grid_resolution, allowed_sphere_radius,
            search_stencil ? search_stencil : av_default_search_stencil(), 0.0, -1.0);
    // This door's convention: the attachment coordinate is the one the caller
    // handed in, not the one the solver snapped to a lattice.
    av.set_attachment_point(source_xyz);

    std::map<std::string, std::string> params;
    std::ostringstream s;
    params["backend"] = "imp_bff";
    s.str(""); s << linker_length;    params["linker_length"] = s.str();
    s.str(""); s << linker_width;     params["linker_width"] = s.str();
    s.str(""); s << r1 << ", " << r2 << ", " << r3;
    params["dye_radii"] = s.str();
    s.str(""); s << grid_resolution;  params["grid_resolution"] = s.str();
    s.str(""); s << allowed_sphere_radius;
    params["allowed_sphere_radius"] = s.str();
    s.str(""); s << (search_stencil ? search_stencil : av_default_search_stencil());
    params["search_stencil"] = s.str();
    av.set_params(params);
    return av;
}


ProbeAccessibleVolume get_av_from_pdb(
        const std::string& pdb_path, const std::string& chain, int resseq,
        const std::string& atom_name, double linker_length, double linker_width,
        double r1, double r2, double r3, double grid_resolution,
        double allowed_sphere_radius, int search_stencil, double radius_scale,
        const std::string& insertion_code) {
    double* atoms = 0;
    int n_atoms = 0;
    load_structure_with_vdw(pdb_path, &atoms, &n_atoms, radius_scale);
    double* src = 0;
    int n_src = 0;
    get_attachment_point(pdb_path, chain, resseq, atom_name, &src, &n_src, insertion_code);
    if (n_src != 3) {
        std::free(atoms);
        std::free(src);
        IMP_THROW("no attachment atom " << chain << ":" << resseq << insertion_code << ":"
                  << atom_name
                  << " in " << pdb_path, ValueException);
    }
    const std::vector<double> source(src, src + 3);
    ProbeAccessibleVolume av = get_av(atoms, n_atoms / 4, 4, source, linker_length, linker_width,
                                 r1, r2, r3, grid_resolution, allowed_sphere_radius,
                                 search_stencil);
    std::free(atoms);
    std::free(src);
    return av;
}

namespace {
//! What `IMP::atom::read_pdb` with a `NonWaterPDBSelector` keeps of a file:
//! the first model, alternate location blank or `A`, no water.
bool read_like_imp_non_water(const PDBAtomRecord& row) {
    if (row.model > 1) return false;
    if (!(row.alt_loc.empty() || row.alt_loc == "A")) return false;
    return row.res_name != "HOH" && row.res_name != "DOD";
}

//! `IMP::atom::Selection` by atom type: a HETATM atom's type is `HET:<name>`.
bool names_the_atom(const PDBAtomRecord& row, const std::string& atom_name) {
    if (!row.hetatm) return row.atom_name == atom_name;
    const std::string prefix = "HET:";
    if (atom_name.compare(0, prefix.size(), prefix) != 0) return false;
    return internal::trimmed(atom_name.substr(prefix.size())) == row.atom_name;
}
}  // namespace

IMP::algebra::Vector3D av_position_radii(const std::string& position_json) {
    const nlohmann::json j = nlohmann::json::parse(position_json);
    const bool av3 = j.value("simulation_type", std::string("AV1")) == "AV3";
    return IMP::algebra::Vector3D(
            j.value("radius1", av3 ? AV_DEFAULT_AV3_RADIUS1 : AV_DEFAULT_RADIUS1),
            j.value("radius2", av3 ? AV_DEFAULT_AV3_RADIUS2 : 0.0),
            j.value("radius3", av3 ? AV_DEFAULT_AV3_RADIUS3 : 0.0));
}

//! A structure's atoms as the structure doors read them.
/*! One reading serves every position of a plan: the records, the same atoms as
    a strip mask reads them, and IMP's radius of each. */
struct StructureAtoms {
    std::vector<PDBAtomRecord> rows;
    std::vector<SelectionAtom> atoms;
    std::vector<double> radius;

    explicit StructureAtoms(const std::vector<PDBAtomRecord>& records) : rows(records) {
        atoms.reserve(rows.size());
        radius.reserve(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const PDBAtomRecord& row = rows[i];
            SelectionAtom a;
            a.index = static_cast<int>(i) + 1;
            a.id = row.serial;
            a.hetatm = row.hetatm;
            a.name = internal::upper(row.atom_name);
            a.resn = internal::upper(row.res_name);
            a.chain = row.chain;
            a.alt = row.alt_loc;
            a.elem = internal::upper(row.element);
            a.resi = row.resseq;
            if (!row.insertion_code.empty())
                a.resi_text = std::to_string(row.resseq) + row.insertion_code;
            a.x = row.x; a.y = row.y; a.z = row.z;
            atoms.push_back(a);
            radius.push_back(imp_atom_radius(row.res_name, row.atom_name));
        }
    }
};

//! The atoms of a PDB file.
std::shared_ptr<const StructureAtoms> structure_atoms(const std::string& pdb_path) {
    static avb::RecentFiles<StructureAtoms> files;
    return files.get(pdb_path, [](const std::string& path) {
        return StructureAtoms(avb::parse_pdb<true>(path));
    });
}

//! An fps.json position's AV fields, read the way the dictionary states them.
struct AVPositionFields {
    std::string chain, insertion_code, atom, strip_mask;
    int resseq = 0, stencil = 0;
    double linker_length = 0, linker_width = 0, r1 = 0, r2 = 0, r3 = 0, step = 0;
    double allowed = 0, cv_thickness = 0, cv_fraction = -1, radius_scale = 1;
    bool olga_radii = false, chain_weighting = false;
};

//! The atom a position's linker is tied to, as `IMP::atom::Selection` finds it.
bool is_attachment_atom(const PDBAtomRecord& row, const AVPositionFields& p) {
    return row.resseq == p.resseq && row.insertion_code == p.insertion_code &&
           (p.chain.empty() || row.chain == p.chain) && read_like_imp_non_water(row) &&
           names_the_atom(row, p.atom);
}

//! The structure door's volume: the obstacles at IMP's radii times the scale
//! (or at Olga's), less what the strip mask names, the attachment atom found
//! (by chain, number, insertion code and name), the lattice search.
ProbeAccessibleVolume av_from_structure_atoms(const StructureAtoms& s,
                                              const AVPositionFields& p) {
    if (!(p.radius_scale > 0.0)) {
        IMP_THROW("get_av_from_structure: radius_scale must be positive, got "
                          << p.radius_scale, ValueException);
    }
    const std::string mask = internal::trimmed(p.strip_mask);
    const std::vector<int> stripped =
            parse_strip_mask(mask.empty() ? default_strip_mask(p.chain, p.resseq, p.atom,
                                                               p.insertion_code)
                                          : mask)
                    .evaluate(s.atoms);
    const std::string site_name = internal::upper(internal::trimmed(p.atom));

    // The obstacles in file order, each at IMP's radius times the one scale
    // (#imp_atom_radius is read_pdb's radius); the attachment atom is the first
    // one the selection names, and it stays an obstacle the raster subtracts.
    std::vector<IMP::algebra::Vector4D> spheres;
    spheres.reserve(s.rows.size());
    bool found = false;
    IMP::algebra::Vector3D source(0.0, 0.0, 0.0);
    double source_radius = 0.0;
    for (std::size_t i = 0; i < s.rows.size(); ++i) {
        const PDBAtomRecord& row = s.rows[i];
        const bool at_site = row.resseq == p.resseq &&
                             row.insertion_code == p.insertion_code &&
                             (p.chain.empty() || row.chain == p.chain);
        // the attachment atom stays, whatever the mask names
        if (stripped[i] && !(at_site && !site_name.empty() && s.atoms[i].name == site_name))
            continue;
        if (!read_like_imp_non_water(row)) continue;
        const double radius =
                p.olga_radii ? olga_vdw_radius(row.hetatm ? "HET:" + row.atom_name : row.atom_name)
                             : s.radius[i] * p.radius_scale;
        // read_pdb keeps a coordinate as a float (IMP's atom_xcoord); the same
        // rounding here, or a coordinate on a voxel boundary lands differently.
        const double x = static_cast<float>(row.x), y = static_cast<float>(row.y),
                     z = static_cast<float>(row.z);
        spheres.push_back(IMP::algebra::Vector4D(x, y, z, radius));
        if (!found && is_attachment_atom(row, p)) {
            found = true;
            source = IMP::algebra::Vector3D(x, y, z);
            source_radius = radius;
        }
    }
    if (!found) {
        IMP_THROW("Attachment site " << p.chain << ":" << p.resseq << p.insertion_code << ":"
                                     << p.atom << " not found",
                  ValueException);
    }

    ProbeAccessibleVolume av = get_av_lattice(
            spheres, source, source_radius, p.linker_length, p.linker_width, p.r1, p.r2, p.r3,
            p.step, p.allowed, p.stencil ? p.stencil : av_default_search_stencil(),
            p.cv_thickness, p.cv_fraction, p.chain_weighting);
    std::vector<double> attachment(3);
    attachment[0] = source[0];
    attachment[1] = source[1];
    attachment[2] = source[2];
    av.set_attachment_point(attachment);

    // This door's convention: the point weights are forced to one -- except when
    // the weights are the answer. An accessible *contact* volume is nothing but a
    // weighting (its cloud is the plain one, voxel for voxel), so flattening it
    // would hand back a volume that had silently ignored the thickness; the
    // linker's chain statistics are a weighting too, and so is the share of
    // the dye's three radii that fit at a point (AV3): with weights of one it
    // would be the volume of the smallest radius.
    const bool weighted = p.chain_weighting || p.r2 > 0.0 || p.r3 > 0.0 ||
                          (p.cv_thickness > 0.0 && p.cv_fraction >= 0.0 && p.cv_fraction < 1.0);
    if (!weighted) {
        double* points = NULL;
        int n_points = 0;
        av.get_points(&points, &n_points);
        std::vector<double> uniform(points, points + n_points);
        for (int i = 3; i < n_points; i += 4) uniform[i] = 1.0;
        std::free(points);
        av.set_points(uniform);
    }
    return av;
}


ProbeAccessibleVolume get_av_from_structure(
        const std::string& pdb_path, const std::string& chain, int resseq,
        const std::string& atom_name, double linker_length, double linker_width,
        double r1, double r2, double r3, double disc_step,
        const std::string& strip_mask, double allowed_sphere_radius,
        double contact_volume_thickness,
        double contact_volume_trapped_fraction, double radius_scale,
        int search_stencil, const std::string& insertion_code) {
    AVPositionFields p;
    p.chain = chain; p.resseq = resseq; p.insertion_code = insertion_code; p.atom = atom_name;
    p.linker_length = linker_length; p.linker_width = linker_width;
    p.r1 = r1; p.r2 = r2; p.r3 = r3; p.step = disc_step;
    p.strip_mask = strip_mask;
    p.allowed = allowed_sphere_radius;
    p.cv_thickness = contact_volume_thickness;
    p.cv_fraction = contact_volume_trapped_fraction;
    p.radius_scale = radius_scale;
    p.stencil = search_stencil;
    return av_from_structure_atoms(*structure_atoms(pdb_path), p);
}

//! Whether a position describes a volume at all: a fixed point (XYZ), an atom
//! (ATOM) and a rotamer ensemble (R1) do not.
bool has_accessible_volume(const nlohmann::json& position) {
    const std::string type = position.value("simulation_type", std::string("AV1"));
    return type == "AV1" || type == "AV3";
}

AVPositionFields av_position_fields(const std::string& position_json, double disc_step) {
    const nlohmann::json position = nlohmann::json::parse(position_json);
    AVPositionFields f;
    if (!has_accessible_volume(position)) {
        IMP_THROW("simulation_type " << position.at("simulation_type") << " has no "
                  "accessible volume (AV1 and AV3 have one)", ValueException);
    }
    f.chain = position.value("chain_identifier", "");
    f.resseq = position.value("residue_seq_number", 0);
    // StructureTable's name; absent or empty: a residue without one
    f.insertion_code = internal::trimmed(position.value("insertion_code", std::string()));
    f.atom = position.value("atom_name", "CA");
    f.linker_length = position.value("linker_length", AV_DEFAULT_LINKER_LENGTH);
    f.linker_width = position.value("linker_width", AV_DEFAULT_LINKER_WIDTH);
    const IMP::algebra::Vector3D radii = av_position_radii(position_json);
    f.r1 = radii[0]; f.r2 = radii[1]; f.r3 = radii[2];
    const double declared = position.contains("simulation_grid_resolution")
                                    ? position.at("simulation_grid_resolution").get<double>()
                                    : 0.0;
    f.step = AV_DEFAULT_SIMULATION_GRID_RESOLUTION;
    if (disc_step > 0.0) {
        f.step = disc_step;
        if (position.contains("simulation_grid_resolution") &&
            std::abs(declared - f.step) > 1e-9) {
            IMP_THROW("simulation_grid_resolution=" << declared
                              << " in the position disagrees with disc_step=" << f.step,
                      ValueException);
        }
    } else if (position.contains("simulation_grid_resolution")) {
        IMP_THROW("the position declares simulation_grid_resolution=" << declared
                          << " but no disc_step was given, so the AV would be "
                             "built at the default disc_step",
                  ValueException);
    }
    f.olga_radii = av_radii_source_from_string(position.value(
                           "radii_source", av_radii_source_to_string(AV_RADII_IMP))) ==
                   AV_RADII_OLGA;
    f.strip_mask = position_strip_mask(position_json);
    // absent: FPS's allowed sphere for this position's own width
    f.allowed = position.contains("allowed_sphere_radius")
                        ? position.at("allowed_sphere_radius").get<double>()
                        : av_derived_allowed_sphere_radius(f.linker_width);
    f.cv_thickness = position.value("contact_volume_thickness", 0.0);
    f.cv_fraction = position.value("contact_volume_trapped_fraction", -1.0);
    f.chain_weighting = position.value("chain_weighting", false);
    f.radius_scale = position.value("radius_scale", AV_DEFAULT_RADIUS_SCALE);
    // the position's link search, else the process default
    f.stencil = av_link_search_stencil(
            position.value("link_search", av_default_link_search()));
    return f;
}

ProbeAccessibleVolume get_av_from_structure(
        const std::string& pdb_path, const std::string& position_json,
        double disc_step) {
    return av_from_structure_atoms(*structure_atoms(pdb_path),
                                   av_position_fields(position_json, disc_step));
}

std::vector<std::string> get_av_position_unused_fields(const std::string& position_json) {
    const nlohmann::json p = nlohmann::json::parse(position_json);
    std::vector<std::string> out;
    if (!p.is_object()) return out;
    // what av_position_fields reads
    static const std::set<std::string> read = {
            "chain_identifier", "residue_seq_number", "insertion_code", "atom_name",
            "linker_length", "linker_width", "radius1", "radius2", "radius3",
            "simulation_grid_resolution", "allowed_sphere_radius",
            "contact_volume_thickness", "contact_volume_trapped_fraction", "strip_mask",
            "chain_weighting", "radii_source", "radius_scale", "link_search",
            // read by get_avs_for_structure
            "body_id",
            // names, which say nothing about the volume
            "residue_name", "dye_name"};
    std::map<std::string, nlohmann::json> defaults;
    for (const FPSField& f : fps_position_fields())
        defaults[f.name] = f.default_json.empty() ? nlohmann::json()
                                                  : nlohmann::json::parse(f.default_json);
    for (auto it = p.begin(); it != p.end(); ++it) {
        if (read.count(it.key())) continue;
        if (it.key() == "simulation_type" && has_accessible_volume(p)) continue;
        const auto known = defaults.find(it.key());
        // a known field at its default asks for nothing
        if (known != defaults.end() && (it.value().is_null() || it.value() == known->second))
            continue;
        out.push_back(it.key());
    }
    return out;
}

std::map<std::string, ProbeAccessibleVolume> get_avs_for_structure(
        const std::string& positions_json, const std::string& pdb_path_or_json,
        double disc_step) {
    nlohmann::json positions = nlohmann::json::parse(positions_json);
    if (!positions.is_object()) {
        IMP_THROW("positions must be a JSON object keyed by name", ValueException);
    }
    if (positions.contains("Positions") && positions["Positions"].is_object()) {
        // the whole document: its own mask counts for every position
        const std::string mask = positions.contains("strip_mask") && positions["strip_mask"].is_string()
                                         ? positions["strip_mask"].get<std::string>()
                                         : std::string();
        nlohmann::json section = positions["Positions"];
        if (!mask.empty()) {
            for (auto it = section.begin(); it != section.end(); ++it)
                it.value()["strip_mask"] = position_strip_mask(it.value().dump(), mask);
        }
        positions = section;
    }
    std::vector<std::string> paths;
    if (!pdb_path_or_json.empty() && pdb_path_or_json[0] == '[') {
        const nlohmann::json arr = nlohmann::json::parse(pdb_path_or_json);
        for (const auto& p : arr) paths.push_back(p.get<std::string>());
    } else {
        // One path, or a comma-separated list (the historical spelling).
        std::istringstream list(pdb_path_or_json);
        for (std::string one; std::getline(list, one, ',');)
            if (!one.empty()) paths.push_back(one);
    }
    if (paths.empty()) IMP_THROW("no structure to place the positions on", ValueException);

    std::map<std::string, ProbeAccessibleVolume> out;
    for (auto it = positions.begin(); it != positions.end(); ++it) {
        const std::string& name = it.key();
        const nlohmann::json& p = it.value();
        try {
            const int body = p.value("body_id", 0);
            const std::string& path =
                    paths[body >= 0 && static_cast<std::size_t>(body) < paths.size() ? body : 0];
            const double step =
                    disc_step > 0.0 ? disc_step
                                    : p.value("simulation_grid_resolution",
                                              AV_DEFAULT_SIMULATION_GRID_RESOLUTION);
            const std::shared_ptr<const StructureAtoms> atoms = structure_atoms(path);
            bool there = false;
            AVPositionFields f;
            if (has_accessible_volume(p)) {
                f = av_position_fields(p.dump(), step);
                for (const PDBAtomRecord& row : atoms->rows)
                    there = there || is_attachment_atom(row, f);
            }
            if (!there) {
                out[name] = ProbeAccessibleVolume(std::vector<double>(), std::vector<double>(),
                                                  std::vector<double>(), step, name);
                continue;
            }
            ProbeAccessibleVolume av = av_from_structure_atoms(*atoms, f);
            av.set_position_name(name);
            std::map<std::string, std::string> params;
            for (auto field = p.begin(); field != p.end(); ++field)
                params[field.key()] = field.value().dump();
            av.set_params(params);
            out[name] = av;
        } catch (const IOException&) {
            throw;   // the structure, not the position
        } catch (const std::exception& e) {
            IMP_THROW("position '" << name << "': " << e.what(), ValueException);
        }
    }
    return out;
}

// -- the anchor-centred mode (PRD-158): one grid centred on the anchor, one
// search, one dye exclusion (internal/AVLatticeKernel.h) --------------------

namespace {
//! (N, 4) doubles as the kernel's (4, N) floats.
Eigen::Matrix4Xf av_grid_atoms(double* atoms_xyzr, int n_atoms, int n_cols) {
    if (n_cols != 4) {
        IMP_THROW("obstacles must be (N, 4) of x, y, z, radius, not (" << n_atoms
                          << ", " << n_cols << ")",
                  ValueException);
    }
    Eigen::Matrix4Xf a(4, n_atoms);
    for (int i = 0; i < n_atoms; ++i)
        for (int k = 0; k < 4; ++k)
            a(k, i) = static_cast<float>(atoms_xyzr[static_cast<std::size_t>(i) * 4 + k]);
    return a;
}

Eigen::Vector3f av_grid_anchor(const std::vector<double>& s) {
    if (s.size() != 3) {
        IMP_THROW("the anchor is three coordinates, not " << s.size(), ValueException);
    }
    return Eigen::Vector3f(static_cast<float>(s[0]), static_cast<float>(s[1]),
                           static_cast<float>(s[2]));
}

AVGrid av_grid_from_kernel(internal::avk::Grid3D&& g) {
    std::vector<double> origin(g.originXYZ.begin(), g.originXYZ.end());
    std::vector<int> shape(g.shape.begin(), g.shape.end());
    return AVGrid(std::move(g.grid), origin, shape, g.discStep);
}

internal::avk::Grid3D av_grid_to_kernel(const AVGrid& g) {
    const std::vector<int> sh = g.get_shape();
    const std::vector<double> o = g.get_origin();
    internal::avk::Grid3D k({static_cast<uint32_t>(sh[0]), static_cast<uint32_t>(sh[1]),
                             static_cast<uint32_t>(sh[2])},
                            {static_cast<float>(o[0]), static_cast<float>(o[1]),
                             static_cast<float>(o[2])},
                            static_cast<float>(g.get_disc_step()));
    k.grid = g.get_grid_vector();
    return k;
}

//! No cell a dye can occupy: there is nothing to draw a distance from.
bool av_grid_is_empty(const internal::avk::Grid3D& k) {
    return std::none_of(k.grid.begin(), k.grid.end(), [](float v) { return v > 0.0f; });
}
}  // namespace

AVGrid::AVGrid(const std::vector<int>& shape,
                           const std::vector<double>& origin, double disc_step)
        : origin_(origin), shape_(shape), disc_step_(disc_step) {
    if (shape_.size() != 3 || origin_.size() != 3) {
        IMP_THROW("a grid has a shape and an origin of three values each",
                  ValueException);
    }
    grid_.assign(static_cast<std::size_t>(std::max(0, shape_[0])) *
                         std::max(0, shape_[1]) * std::max(0, shape_[2]),
                 0.0f);
}

void AVGrid::get_grid(double** out_view, int* n_out_view) const {
    double* out = internal::new_double_view(grid_.size(), out_view, n_out_view);
    if (out == nullptr) return;
    for (std::size_t i = 0; i < grid_.size(); ++i) out[i] = grid_[i];
}

void AVGrid::set_grid(const std::vector<double>& values) {
    if (values.size() != grid_.size()) {
        IMP_THROW("the grid has " << grid_.size() << " cells, not " << values.size(),
                  ValueException);
    }
    for (std::size_t i = 0; i < values.size(); ++i) grid_[i] = static_cast<float>(values[i]);
}

void AVGrid::get_points(double** out_view, int* n_rows, int* n_cols) const {
    // Grid3D::points(): the cells above zero, x fastest, as (4, n)
    std::size_t n = 0;
    for (float v : grid_) if (v > 0.0f) ++n;
    int n_out = 0;
    double* out = internal::new_double_view(4 * n, out_view, &n_out);
    if (n_rows) *n_rows = 4;
    if (n_cols) *n_cols = static_cast<int>(n);
    if (out == nullptr) return;
    const int nx = shape_[0], ny = shape_[1];
    const float step = static_cast<float>(disc_step_);
    const float o[3] = {static_cast<float>(origin_[0]), static_cast<float>(origin_[1]),
                        static_cast<float>(origin_[2])};
    std::size_t c = 0;
    for (std::size_t i = 0; i < grid_.size(); ++i) {
        if (!(grid_[i] > 0.0f)) continue;
        const int ix = static_cast<int>(i % nx), iy = static_cast<int>((i / nx) % ny),
                  iz = static_cast<int>(i / (static_cast<std::size_t>(nx) * ny));
        // the kernel's xyz(): float(ijk) * step + origin, in float
        out[0 * n + c] = static_cast<float>(ix) * step + o[0];
        out[1 * n + c] = static_cast<float>(iy) * step + o[1];
        out[2 * n + c] = static_cast<float>(iz) * step + o[2];
        out[3 * n + c] = grid_[i];
        ++c;
    }
}

AVGrid get_av_grid(double* atoms_xyzr, int n_atoms, int n_cols,
                                  const std::vector<double>& source_xyz,
                                  double linker_length, double linker_width,
                                  const std::vector<double>& dye_radii,
                                  double disc_step, double anchor_clearance) {
    const Eigen::Matrix4Xf atoms = av_grid_atoms(atoms_xyzr, n_atoms, n_cols);
    const Eigen::Vector3f source = av_grid_anchor(source_xyz);
    if (dye_radii.size() == 1) {
        return av_grid_from_kernel(internal::avk::dyeDensity(
                atoms, source, static_cast<float>(linker_length),
                static_cast<float>(linker_width), static_cast<float>(dye_radii[0]),
                static_cast<float>(disc_step), static_cast<float>(anchor_clearance)));
    }
    if (dye_radii.size() != 3) {
        IMP_THROW("one dye radius (AV1) or three (AV3), not " << dye_radii.size(),
                  ValueException);
    }
    const Eigen::Vector3f r(static_cast<float>(dye_radii[0]), static_cast<float>(dye_radii[1]),
                            static_cast<float>(dye_radii[2]));
    return av_grid_from_kernel(internal::avk::dyeDensity(
            atoms, source, static_cast<float>(linker_length),
            static_cast<float>(linker_width), r, static_cast<float>(disc_step),
            static_cast<float>(anchor_clearance)));
}

AVGrid get_av_grid_path_lengths(double* atoms_xyzr, int n_atoms, int n_cols,
                                        const std::vector<double>& source_xyz,
                                        double linker_length, double linker_width,
                                        double dye_radius, double disc_step,
                                        double anchor_clearance) {
    return av_grid_from_kernel(internal::avk::minLinkerLength(
            av_grid_atoms(atoms_xyzr, n_atoms, n_cols), av_grid_anchor(source_xyz),
            static_cast<float>(linker_length), static_cast<float>(linker_width),
            static_cast<float>(dye_radius), static_cast<float>(disc_step),
            static_cast<float>(anchor_clearance)));
}

AVGrid add_av_grid_weights(const AVGrid& grid, double* xyzrq,
                                  int n_rows, int n_cols) {
    if (n_cols != 5) {
        IMP_THROW("weights must be (N, 5) of x, y, z, radius, weight", ValueException);
    }
    Eigen::Matrix<float, 5, Eigen::Dynamic> w(5, n_rows);
    for (int i = 0; i < n_rows; ++i)
        for (int k = 0; k < 5; ++k)
            w(k, i) = static_cast<float>(xyzrq[static_cast<std::size_t>(i) * 5 + k]);
    return av_grid_from_kernel(internal::avk::addWeights(av_grid_to_kernel(grid), w));
}

double get_av_grid_mean_distance(const AVGrid& g1, const AVGrid& g2,
                              int nsamples) {
    const internal::avk::Grid3D k1 = av_grid_to_kernel(g1), k2 = av_grid_to_kernel(g2);
    if (av_grid_is_empty(k1) || av_grid_is_empty(k2))
        return std::numeric_limits<double>::quiet_NaN();
    return internal::avk::meanDistance(k1, k2, static_cast<unsigned>(nsamples));
}

double get_av_grid_mean_efficiency(const AVGrid& g1, const AVGrid& g2,
                                double R0, int nsamples) {
    const internal::avk::Grid3D k1 = av_grid_to_kernel(g1), k2 = av_grid_to_kernel(g2);
    if (av_grid_is_empty(k1) || av_grid_is_empty(k2))
        return std::numeric_limits<double>::quiet_NaN();
    return internal::avk::meanEfficiency(k1, k2, static_cast<float>(R0),
                                         static_cast<unsigned>(nsamples));
}

void get_av_grid_distance_samples(const AVGrid& g1, const AVGrid& g2,
                               int nsamples, double** out_view, int* n_out_view) {
    const internal::avk::Grid3D k1 = av_grid_to_kernel(g1), k2 = av_grid_to_kernel(g2);
    std::vector<float> d;
    if (!av_grid_is_empty(k1) && !av_grid_is_empty(k2))
        d = internal::avk::sampleDistanceDistInv(k1, k2, static_cast<unsigned>(nsamples));
    double* out = internal::new_double_view(d.size(), out_view, n_out_view);
    if (out == nullptr) return;
    for (std::size_t i = 0; i < d.size(); ++i) out[i] = d[i];
}

// -- screening against an fps.json network (Olga's screening) --------------

namespace {
//! A view of `rows x cols` doubles, copied from \p v.
void fps_screening_view(const std::vector<double>& v, int rows, int cols,
                        double** out_view, int* n_rows, int* n_cols) {
    int n = 0;
    double* out = internal::new_double_view(v.size(), out_view, &n);
    if (n_rows) *n_rows = rows;
    if (n_cols) *n_cols = cols;
    if (out != nullptr && !v.empty()) std::memcpy(out, v.data(), v.size() * sizeof(double));
}

//! The ATOM/HETATM lines of every model of a PDB (one entry when it has no MODEL record).
std::vector<std::vector<std::string> > fps_screening_models(const std::string& path) {
    std::ifstream in(path);
    if (!in) IMP_THROW("cannot read " << path, IOException);
    std::vector<std::vector<std::string> > models(1);
    bool in_model = false;
    std::string line;
    while (std::getline(in, line)) {
        const std::string rec = line.substr(0, 6);
        if (rec == "MODEL ") {
            if (in_model || !models.back().empty()) models.emplace_back();
            in_model = true;
        } else if (rec == "ENDMDL") {
            in_model = false;
        } else if (rec == "ATOM  " || rec == "HETATM") {
            models.back().push_back(line);
        }
    }
    while (!models.empty() && models.back().empty()) models.pop_back();
    return models;
}

std::string fps_screening_base(const std::string& path) {
    const std::size_t s = path.find_last_of("/\\");
    return s == std::string::npos ? path : path.substr(s + 1);
}

//! The frames of a screen: every MODEL of every PDB, or a topology's atoms
//! with each trajectory frame's coordinates; (name, PDB lines ending "\n").
typedef std::vector<std::pair<std::string, std::vector<std::string> > > FPSFrames;

FPSFrames fps_frames(const std::vector<std::string>& structure_paths,
                     const std::string& trajectory_path, int max_frames) {
    FPSFrames frames;
    if (!trajectory_path.empty()) {
        const std::vector<std::vector<std::string> > top = fps_screening_models(structure_paths[0]);
        if (top.empty()) IMP_THROW(structure_paths[0] << " has no atoms", ValueException);
        const std::vector<std::string>& lines = top[0];
        const int n_atoms = static_cast<int>(lines.size());
        double* xyz = nullptr; int n_xyz = 0;
        const std::string ext = trajectory_path.size() > 4
                ? trajectory_path.substr(trajectory_path.size() - 4) : "";
        if (ext == ".xtc") read_xtc(trajectory_path, max_frames, &xyz, &n_xyz);
        else read_trajectory(trajectory_path, n_atoms, max_frames, &xyz, &n_xyz);
        std::unique_ptr<double, void (*)(void*)> owned(xyz, std::free);
        if (n_xyz % (3 * n_atoms) != 0)
            IMP_THROW("the trajectory's frames have " << n_xyz << " coordinates, not a multiple of "
                              << 3 * n_atoms << " (the topology's " << n_atoms << " atoms)",
                      ValueException);
        const int nf = n_xyz / (3 * n_atoms);
        const std::string base = fps_screening_base(trajectory_path);
        for (int f = 0; f < nf; ++f) {
            std::vector<std::string> out(lines);
            for (int a = 0; a < n_atoms; ++a) {
                std::string& l = out[a];
                if (l.size() < 54) l.resize(54, ' ');
                char c[32];
                for (int k = 0; k < 3; ++k) {
                    std::snprintf(c, sizeof(c), "%8.3f", xyz[(static_cast<std::size_t>(f) * n_atoms + a) * 3 + k]);
                    l.replace(30 + 8 * k, 8, c, 8);
                }
            }
            for (std::string& l : out) l += "\n";
            frames.emplace_back(base + " #" + std::to_string(f + 1), out);
        }
    } else {
        for (const std::string& path : structure_paths) {
            const std::string base = fps_screening_base(path);
            const std::vector<std::vector<std::string> > models = fps_screening_models(path);
            if (models.empty()) IMP_THROW(path << " has no ATOM/HETATM records", ValueException);
            for (std::size_t m = 0; m < models.size(); ++m) {
                std::vector<std::string> lines(models[m]);
                for (std::string& l : lines) l += "\n";
                frames.emplace_back(models.size() == 1 ? base : base + " #" + std::to_string(m + 1), lines);
            }
            if (max_frames >= 0 && static_cast<int>(frames.size()) >= max_frames) break;
        }
        if (max_frames >= 0 && static_cast<int>(frames.size()) > max_frames) frames.resize(max_frames);
    }
    return frames;
}

//! The atoms of one frame.
StructureAtoms fps_frame_atoms(const FPSFrames::value_type& frame) {
    std::string text;
    for (const std::string& l : frame.second) text += l;
    std::istringstream in(text);
    return StructureAtoms(avb::parse_pdb_stream(in, frame.first, true));
}

//! A position's volume in one frame, from its fps.json fields; null when the
//! position has no volume there (no attachment atom, or no point left).
std::unique_ptr<ProbeAccessibleVolume> fps_frame_av(const StructureAtoms& frame,
                                                    const nlohmann::json& pos) {
    std::unique_ptr<ProbeAccessibleVolume> av;
    try {
        const double step = pos.value("simulation_grid_resolution",
                                      AV_DEFAULT_SIMULATION_GRID_RESOLUTION);
        av.reset(new ProbeAccessibleVolume(
                av_from_structure_atoms(frame, av_position_fields(pos.dump(), step))));
        if (av->get_n_points() == 0) av.reset();
    } catch (const IMP::ValueException&) {
        av.reset();
    }
    return av;
}
}  // namespace

void FPSScreening::get_model(double** out_view, int* n_rows, int* n_cols) const {
    fps_screening_view(model, (int) frame_names.size(), (int) distance_names.size(), out_view, n_rows, n_cols);
}
void FPSScreening::get_residual(double** out_view, int* n_rows, int* n_cols) const {
    fps_screening_view(residual, (int) frame_names.size(), (int) distance_names.size(), out_view, n_rows, n_cols);
}
void FPSScreening::get_chi2(double** out_view, int* n_rows, int* n_cols) const {
    fps_screening_view(chi2, (int) frame_names.size(), (int) set_names.size(), out_view, n_rows, n_cols);
}
void FPSScreening::get_chi2r(double** out_view, int* n_rows, int* n_cols) const {
    fps_screening_view(chi2r, (int) frame_names.size(), (int) set_names.size(), out_view, n_rows, n_cols);
}

std::string FPSScreening::get_table(const std::string& sep) const {
    std::ostringstream o;
    o.precision(6);
    o << "structure";
    for (const std::string& n : set_names) o << sep << "chi2 " << n;
    for (const std::string& n : set_names) o << sep << "chi2r " << n;
    for (std::size_t d = 0; d < distance_names.size(); ++d)
        o << sep << distance_names[d] << " (" << distance_types[d] << ")";
    o << "\n";
    const std::size_t nd = distance_names.size(), ns = set_names.size();
    for (std::size_t f = 0; f < frame_names.size(); ++f) {
        o << frame_names[f];
        for (std::size_t k = 0; k < ns; ++k) o << sep << chi2[f * ns + k];
        for (std::size_t k = 0; k < ns; ++k) o << sep << chi2r[f * ns + k];
        for (std::size_t d = 0; d < nd; ++d) o << sep << model[f * nd + d];
        o << "\n";
    }
    return o.str();
}

FPSScreening screen_fps_network(const std::string& fps_json,
                                const std::vector<std::string>& structure_paths,
                                const std::string& trajectory_path, int n_samples,
                                int max_frames) {
    const nlohmann::json doc = nlohmann::json::parse(fps_json);
    const nlohmann::json positions = doc.value("Positions", nlohmann::json::object());
    const nlohmann::json distances = doc.value("Distances", nlohmann::json::object());
    if (distances.empty()) IMP_THROW("the document has no Distances", ValueException);
    if (structure_paths.empty()) IMP_THROW("no structure to screen", ValueException);
    FPSScreening out;

    struct Dist { std::string name, p1, p2, type; double value, eneg, epos, r0; bool measured; };
    std::vector<Dist> dist;
    for (auto it = distances.begin(); it != distances.end(); ++it) {
        const nlohmann::json& d = it.value();
        Dist x;
        x.name = it.key();
        x.p1 = d.value("position1_name", std::string());
        x.p2 = d.value("position2_name", std::string());
        for (const std::string& p : {x.p1, x.p2}) {
            if (!positions.contains(p))
                IMP_THROW("distance " << x.name << ": position '" << p << "' is not in Positions",
                          ValueException);
        }
        x.type = d.value("distance_type", std::string("RDAMean"));
        if (x.type != "RDAMean" && x.type != "RDAMeanE" && x.type != "Rmp")
            IMP_THROW("distance " << x.name << ": distance_type " << x.type
                              << " is not RDAMean, RDAMeanE or Rmp", ValueException);
        x.value = d.value("distance", -1.0);
        x.eneg = d.value("error_neg", -1.0);
        x.epos = d.value("error_pos", -1.0);
        x.r0 = d.value("Forster_radius", 52.0);
        x.measured = x.value > 0.0 && x.eneg > 0.0 && x.epos > 0.0;
        dist.push_back(x);
    }
    std::map<std::string, std::size_t> dindex;
    for (std::size_t i = 0; i < dist.size(); ++i) dindex[dist[i].name] = i;

    struct Set { std::string name; std::vector<std::size_t> d; int max_nan; double penalty; };
    std::vector<Set> sets;
    const std::string chi2_key = "\xcf\x87\xc2\xb2";   // "χ²"
    const nlohmann::json score_sets = doc.contains(chi2_key) ? doc.at(chi2_key)
                                    : doc.value("chi2", nlohmann::json::object());
    for (auto it = score_sets.begin(); it != score_sets.end(); ++it) {
        Set st;
        st.name = it.key();
        for (const auto& n : it.value().value("distances", nlohmann::json::array())) {
            const std::string dn = n.get<std::string>();
            if (!dindex.count(dn)) {
                // a stale entry (the distance was renamed or removed): left
                // out of the set and said so, as Olga's screening skips it
                out.warnings.push_back("score set " + st.name +
                                       ": unknown distance " + dn + " left out");
                continue;
            }
            st.d.push_back(dindex[dn]);
        }
        st.max_nan = it.value().value("maximum_NaNs_allowed", 0);
        st.penalty = it.value().value("penalty_NaN", 0.0);
        sets.push_back(st);
    }
    if (sets.empty()) {
        Set st; st.name = "chi2"; st.max_nan = 0; st.penalty = 0.0;
        for (std::size_t i = 0; i < dist.size(); ++i) if (dist[i].measured) st.d.push_back(i);
        if (!st.d.empty()) sets.push_back(st);
    }

    // the frames, each a PDB file
    const FPSFrames frames = fps_frames(structure_paths, trajectory_path, max_frames);

    for (const Dist& d : dist) { out.distance_names.push_back(d.name); out.distance_types.push_back(d.type); }
    for (const Set& st : sets) out.set_names.push_back(st.name);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (const auto& fr : frames) {
        out.frame_names.push_back(fr.first);
        const StructureAtoms frame_atoms = fps_frame_atoms(fr);
        std::map<std::string, std::unique_ptr<ProbeAccessibleVolume> > avs;
        std::string failed;
        auto av_of = [&](const std::string& name) -> const ProbeAccessibleVolume* {
            auto it = avs.find(name);
            if (it != avs.end()) return it->second.get();
            std::unique_ptr<ProbeAccessibleVolume> av;
            if (positions.contains(name)) av = fps_frame_av(frame_atoms, positions.at(name));
            if (!av) failed += (failed.empty() ? "" : ";") + name;
            return (avs[name] = std::move(av)).get();
        };
        std::vector<double> contrib(dist.size(), nan);
        for (std::size_t i = 0; i < dist.size(); ++i) {
            const Dist& d = dist[i];
            const ProbeAccessibleVolume* a = av_of(d.p1);
            const ProbeAccessibleVolume* b = av_of(d.p2);
            double m = nan;
            if (a && b) {
                if (d.type == "Rmp") m = a->dRmp(*b);
                else if (d.type == "RDAMean") m = a->dRDA(*b, n_samples);
                else m = a->dRDAE(*b, d.r0, n_samples);
            }
            out.model.push_back(m);
            double r = nan;
            if (d.measured && !std::isnan(m)) {
                r = (m - d.value) / (m < d.value ? d.eneg : d.epos);
                contrib[i] = r * r;
            }
            out.residual.push_back(r);
        }
        for (const Set& st : sets) {
            int nans = 0; double total = 0.0;
            for (std::size_t i : st.d) {
                if (std::isnan(contrib[i])) ++nans; else total += contrib[i];
            }
            out.chi2.push_back(nans <= st.max_nan ? total + st.penalty * nans : nan);
            out.chi2r.push_back(nans == 0 && !st.d.empty() ? total / st.d.size() : nan);
        }
        out.failed.push_back(failed);
    }
    return out;
}

/* ------------------------------------------------------------------------
 * design_probe_network: every probe-network selector on fps.json positions
 * ------------------------------------------------------------------------ */

void ProbeNetworkDesign::get_predictions(double** out_view, int* n_rows, int* n_cols) const {
    fps_screening_view(predictions, (int) frame_names.size(), (int) pair_names.size(),
                       out_view, n_rows, n_cols);
}
void ProbeNetworkDesign::get_rmsd(double** out_view, int* n_rows, int* n_cols) const {
    fps_screening_view(rmsd, (int) frame_names.size(), (int) frame_names.size(),
                       out_view, n_rows, n_cols);
}
void ProbeNetworkDesign::get_term_losses(double** out_view, int* n_rows, int* n_cols) const {
    const int nt = (int) term_names.size();
    fps_screening_view(term_losses, nt ? (int) (term_losses.size() / nt) : 0, nt,
                       out_view, n_rows, n_cols);
}

namespace {
double network_efficiency(double r, double r0) {
    if (!std::isfinite(r)) return std::numeric_limits<double>::quiet_NaN();
    return 1.0 / (1.0 + std::pow(r / r0, 6.0));
}

//! (chain, resseq, insertion code) -> CA coordinates of one frame's lines.
typedef std::tuple<char, int, char> FrameResidue;
std::map<FrameResidue, std::array<double, 3> > frame_calpha(
        const std::vector<std::string>& lines) {
    std::map<FrameResidue, std::array<double, 3> > out;
    for (const std::string& l : lines) {
        if (l.size() < 54 || l.compare(12, 4, " CA ") != 0) continue;
        if (l[16] != ' ' && l[16] != 'A') continue;   // first alternate location
        try {
            const int seq = std::stoi(l.substr(22, 4));
            out[FrameResidue(l[21], seq, l[26])] = {std::stod(l.substr(30, 8)),
                                               std::stod(l.substr(38, 8)),
                                               std::stod(l.substr(46, 8))};
        } catch (const std::exception&) {
        }
    }
    return out;
}

//! The B-factor (pLDDT on a predicted model) of an atom, NaN when absent.
double frame_bfactor(const std::vector<std::string>& lines, const std::string& chain,
                     int resseq, const std::string& insertion_code, const std::string& atom) {
    for (const std::string& l : lines) {
        if (l.size() < 66 || (l.compare(0, 4, "ATOM") != 0 && l.compare(0, 6, "HETATM") != 0))
            continue;
        if (!chain.empty() && l[21] != chain[0]) continue;
        int seq;
        try { seq = std::stoi(l.substr(22, 4)); } catch (const std::exception&) { continue; }
        if (seq != resseq || internal::trimmed(l.substr(26, 1)) != insertion_code) continue;
        std::string name = l.substr(12, 4);
        name.erase(0, name.find_first_not_of(' '));
        name.erase(name.find_last_not_of(' ') + 1);
        if (name != atom) continue;
        try { return std::stod(l.substr(60, 6)); } catch (const std::exception&) { break; }
    }
    return std::numeric_limits<double>::quiet_NaN();
}

template <class T>
std::vector<T> take_view(T* p, int n) {
    std::vector<T> v(p, p + (p ? n : 0));
    std::free(p);
    return v;
}
}  // namespace

ProbeNetworkDesign design_probe_network(const std::string& fps_json,
                                    const std::vector<std::string>& structure_paths,
                                    const std::string& trajectory_path,
                                    const std::string& options_json) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const nlohmann::json doc = nlohmann::json::parse(fps_json);
    const nlohmann::json opt = nlohmann::json::parse(options_json.empty() ? "{}" : options_json);
    ProbeNetworkDesign out;
    out.method = opt.value("method", std::string("network"));
    out.measure = opt.value("measure", std::string("E"));
    if (out.method != "olga" && out.method != "sites" && out.method != "network")
        IMP_THROW("method " << out.method << " is not olga, sites or network", ValueException);
    const std::string& ms = out.measure;
    if (ms != "E" && ms != "Emp" && ms != "RDAMean" && ms != "RDAMeanE" && ms != "Rmp")
        IMP_THROW("measure " << ms << " is not E, Emp, RDAMean, RDAMeanE or Rmp", ValueException);
    const bool efficiency = ms == "E" || ms == "Emp";
    const double error = opt.value("error", efficiency ? 0.05 : 2.0);
    const double r0_default = opt.value("forster_radius", 52.0);
    const int n_samples = opt.value("n_samples", 20000);
    const int max_frames = opt.value("max_frames", -1);
    const double max_nan_fraction = opt.value("max_nan_fraction", 0.2);
    const double diag_weight = opt.value("diag_weight", 0.99);
    const int max_pairs = opt.value("max_pairs", 10);
    const bool unique_only = opt.value("unique_only", true);
    if (!(error > 0.0)) IMP_THROW("error must be > 0", ValueException);

    // the sites
    const nlohmann::json positions = doc.value("Positions", nlohmann::json::object());
    if (positions.empty()) IMP_THROW("the document has no Positions", ValueException);
    std::map<std::string, int> pindex;
    for (auto it = positions.begin(); it != positions.end(); ++it) {
        pindex[it.key()] = (int) out.position_names.size();
        out.position_names.push_back(it.key());
    }
    const int n_sites = (int) out.position_names.size();
    const int max_sites = opt.value("max_sites", std::min(n_sites, std::max(2, max_pairs)));

    // the candidates
    struct Cand { std::string name; int a, b; double r0; };
    std::vector<Cand> cands;
    auto from_section = [&](const nlohmann::json& sec) {
        for (auto it = sec.begin(); it != sec.end(); ++it) {
            const std::string p1 = it.value().value("position1_name", std::string());
            const std::string p2 = it.value().value("position2_name", std::string());
            if (!pindex.count(p1) || !pindex.count(p2) || p1 == p2) {
                out.notes.push_back("candidate " + it.key() + ": its positions are not in Positions, left out");
                continue;
            }
            cands.push_back({it.key(), pindex[p1], pindex[p2],
                             it.value().value("Forster_radius", r0_default)});
        }
    };
    auto all_pairs = [&]() {
        for (int a = 0; a < n_sites; ++a)
            for (int b = a + 1; b < n_sites; ++b)
                cands.push_back({out.position_names[a] + "-" + out.position_names[b], a, b, r0_default});
    };
    const std::string which = opt.value("candidates", std::string("auto"));
    const nlohmann::json mfe = doc.value("Mean FRET Efficiencies", nlohmann::json::object());
    const nlohmann::json dists = doc.value("Distances", nlohmann::json::object());
    if (which == "all") {
        all_pairs();
    } else if (which == "distances") {
        if (dists.empty()) IMP_THROW("candidates 'distances': the document has none", ValueException);
        from_section(dists);
    } else if (which == "auto") {
        bool placeholders = !dists.empty();
        for (auto it = dists.begin(); it != dists.end(); ++it)
            if (it.value().value("distance", -1.0) >= 0.0 && it.value().value("error_neg", -1.0) >= 0.0
                && it.value().value("error_pos", -1.0) >= 0.0)
                placeholders = false;
        if (!mfe.empty()) from_section(mfe);
        else if (placeholders) from_section(dists);
        else all_pairs();
    } else {
        IMP_THROW("candidates " << which << " is not auto, distances or all", ValueException);
    }
    if (cands.empty()) IMP_THROW("no candidate pair", ValueException);
    const int nc = (int) cands.size();
    for (const Cand& c : cands) {
        out.pair_names.push_back(c.name);
        out.pair_position1.push_back(c.a);
        out.pair_position2.push_back(c.b);
    }

    // the frames and the predictions
    FPSFrames frames = fps_frames(structure_paths, trajectory_path, max_frames);
    const int stride = std::max(1, opt.value("stride", 1));
    if (stride > 1) {
        FPSFrames every;
        for (std::size_t f = 0; f < frames.size(); f += stride) every.push_back(frames[f]);
        frames.swap(every);
    }
    const int nf = (int) frames.size();
    if (nf < 2) IMP_THROW("a network needs an ensemble: at least two frames, got " << nf, ValueException);
    out.predictions.assign((std::size_t) nf * nc, nan);
    std::vector<double> state_distance((std::size_t) nf * nc, nan);   // for the kinetics term
    for (int f = 0; f < nf; ++f) {
        out.frame_names.push_back(frames[f].first);
        const StructureAtoms frame_atoms = fps_frame_atoms(frames[f]);
        std::map<int, std::unique_ptr<ProbeAccessibleVolume> > avs;
        auto av_of = [&](int site) -> const ProbeAccessibleVolume* {
            auto it = avs.find(site);
            if (it != avs.end()) return it->second.get();
            return (avs[site] = fps_frame_av(frame_atoms, positions.at(out.position_names[site]))).get();
        };
        for (int c = 0; c < nc; ++c) {
            const ProbeAccessibleVolume* a = av_of(cands[c].a);
            const ProbeAccessibleVolume* b = av_of(cands[c].b);
            if (!a || !b) continue;
            const double r0 = cands[c].r0;
            double v = nan, r = nan;
            if (ms == "E") { r = a->dRDAE(*b, r0, n_samples); v = network_efficiency(r, r0); }
            else if (ms == "Emp") { r = a->dRmp(*b); v = network_efficiency(r, r0); }
            else if (ms == "RDAMean") { r = v = a->dRDA(*b, n_samples); }
            else if (ms == "RDAMeanE") { r = v = a->dRDAE(*b, r0, n_samples); }
            else { r = v = a->dRmp(*b); }
            out.predictions[(std::size_t) f * nc + c] = v;
            state_distance[(std::size_t) f * nc + c] = r;
        }
    }

    // the frames' RMSD over the CA atoms every frame has
    {
        std::vector<std::map<FrameResidue, std::array<double, 3> > > ca;
        for (const auto& fr : frames) ca.push_back(frame_calpha(fr.second));
        std::vector<FrameResidue> keys;
        for (const auto& kv : ca[0]) {
            bool everywhere = true;
            for (int f = 1; f < nf && everywhere; ++f) everywhere = ca[f].count(kv.first) > 0;
            if (everywhere) keys.push_back(kv.first);
        }
        if (keys.size() < 3) IMP_THROW("the frames share fewer than three CA atoms", ValueException);
        std::vector<double> xyz;
        xyz.reserve((std::size_t) nf * keys.size() * 3);
        for (int f = 0; f < nf; ++f)
            for (const auto& k : keys)
                for (int d = 0; d < 3; ++d) xyz.push_back(ca[f].at(k)[d]);
        double* m = nullptr; int r1 = 0, r2 = 0;
        pairwise_rmsd(xyz.data(), nf, (int) keys.size(), 3, opt.value("superpose", true), &m, &r1, &r2);
        out.rmsd = take_view(m, r1 * r2);
    }

    // Olga's NaN handling: drop a candidate NaN in too many frames, fill the
    // rest from the nearest frame (by RMSD) that has a value
    std::vector<int> kept;
    for (int c = 0; c < nc; ++c) {
        int n_nan = 0;
        for (int f = 0; f < nf; ++f) n_nan += std::isnan(out.predictions[(std::size_t) f * nc + c]);
        if (n_nan == nf || (double) n_nan / nf > max_nan_fraction) {
            out.dropped.push_back(c);
            for (int f = 0; f < nf; ++f) out.predictions[(std::size_t) f * nc + c] = nan;
            continue;
        }
        kept.push_back(c);
        for (int f = 0; f < nf; ++f) {
            double& v = out.predictions[(std::size_t) f * nc + c];
            if (!std::isnan(v)) continue;
            int best = -1;
            for (int g = 0; g < nf; ++g) {
                if (std::isnan(out.predictions[(std::size_t) g * nc + c])) continue;
                if (best < 0 || out.rmsd[(std::size_t) f * nf + g] < out.rmsd[(std::size_t) f * nf + best])
                    best = g;
            }
            v = out.predictions[(std::size_t) best * nc + c];
            state_distance[(std::size_t) f * nc + c] = state_distance[(std::size_t) best * nc + c];
        }
    }
    if (!out.dropped.empty())
        out.notes.push_back(std::to_string(out.dropped.size()) + " candidate(s) without a volume in too "
                            "many frames left out");
    const int nk = (int) kept.size();
    if (nk == 0) IMP_THROW("no candidate has a prediction in enough frames", ValueException);
    std::vector<double> pred((std::size_t) nf * nk), dist_k((std::size_t) nf * nk);
    std::vector<int> pair_sites((std::size_t) nk * 2);
    for (int k = 0; k < nk; ++k) {
        for (int f = 0; f < nf; ++f) {
            pred[(std::size_t) f * nk + k] = out.predictions[(std::size_t) f * nc + kept[k]];
            dist_k[(std::size_t) f * nk + k] = state_distance[(std::size_t) f * nc + kept[k]];
        }
        pair_sites[2 * k] = cands[kept[k]].a;
        pair_sites[2 * k + 1] = cands[kept[k]].b;
    }
    std::vector<double> rmsd(out.rmsd);
    IMP::Pointer<ProbeResolutionTerm> resolution =
            new ProbeResolutionTerm(pred.data(), nf, nk, rmsd.data(), nf, nf, error, diag_weight);
    out.initial_rmsd = resolution->get_initial_rmsd();

    auto pairs_of_sites = [&](const std::vector<int>& sites) {
        std::vector<int> chosen, order;
        std::vector<bool> taken(nk, false);
        for (int s : sites) {
            chosen.push_back(s);
            for (int k = 0; k < nk; ++k) {
                if (taken[k]) continue;
                const bool a = std::find(chosen.begin(), chosen.end(), pair_sites[2 * k]) != chosen.end();
                const bool b = std::find(chosen.begin(), chosen.end(), pair_sites[2 * k + 1]) != chosen.end();
                if (a && b) { taken[k] = true; order.push_back(kept[k]); }
            }
        }
        return order;
    };

    if (out.method == "olga") {
        int* op = nullptr; int nop = 0; double* od = nullptr; int nod = 0;
        select_probe_pairs(pred.data(), nf, nk, rmsd.data(), nf, nf, error, max_pairs, unique_only,
                           diag_weight, &op, &nop, &od, &nod);
        for (int k : take_view(op, nop)) out.selected.push_back(kept[k]);
        out.expected_rmsd = take_view(od, nod);
    } else if (out.method == "sites") {
        int* os = nullptr; int nos = 0; double* od = nullptr; int nod = 0;
        select_probe_positions(pred.data(), nf, nk, rmsd.data(), nf, nf, pair_sites.data(), nk, 2,
                               error, max_sites, diag_weight, &os, &nos, &od, &nod);
        out.selected_sites = take_view(os, nos);
        out.expected_rmsd = take_view(od, nod);
        out.selected = pairs_of_sites(out.selected_sites);
    } else {
        const nlohmann::json w = opt.value("weights", nlohmann::json::object());
        const bool by_sites = opt.value("unit", std::string("pairs")) == "sites";
        // the likelihood weighting by default: Olga's chi-squared tail stops a
        // network on a one-coordinate ensemble after a pair or two
        resolution->set_weighting(opt.value("weighting", std::string("likelihood")));
        IMP::Pointer<ProbeNetworkSelection> sel = new ProbeNetworkSelection(nk);
        sel->set_pair_sites(pair_sites.data(), nk, 2);
        int i_res = -1;
        if (w.value("resolution", 1.0) > 0.0) {
            i_res = (int) out.term_names.size();
            sel->add_term(resolution, w.value("resolution", 1.0));
            out.term_names.push_back("resolution");
        }
        if (w.value("labelling", 0.0) > 0.0) {
            std::map<std::string, double> scores;
            const nlohmann::json ls = opt.value("label_scores", nlohmann::json::object());
            for (auto it = ls.begin(); it != ls.end(); ++it) scores[it.key()] = it.value().get<double>();
            if (scores.empty()) IMP_THROW("weights.labelling needs label_scores (by position name)", ValueException);
            IMP::Pointer<ProbeLabellingTerm> t = new ProbeLabellingTerm(
                    scores, out.position_names, opt.value("mutation_cost", 1.0));
            sel->add_term(t, w.value("labelling", 0.0));
            out.term_names.push_back("labelling");
        }
        if (w.value("confidence", 0.0) > 0.0) {
            std::vector<double> conf;
            for (const std::string& name : out.position_names) {
                const nlohmann::json& pos = positions.at(name);
                conf.push_back(frame_bfactor(frames[0].second, pos.value("chain_identifier", std::string()),
                                             pos.value("residue_seq_number", -1),
                                             internal::trimmed(pos.value("insertion_code",
                                                                         std::string())),
                                             pos.value("atom_name", std::string("CA"))));
            }
            IMP::Pointer<ProbePairCostTerm> t = new ProbePairCostTerm(probe_pair_confidence_costs(
                    conf, pair_sites.data(), nk, 2, opt.value("min_confidence", 70.0)));
            sel->add_term(t, w.value("confidence", 0.0));
            out.term_names.push_back("confidence");
        }
        if (w.value("benefit", 0.0) > 0.0) {
            const nlohmann::json pb = opt.value("pair_benefits", nlohmann::json::object());
            std::vector<double> p(nk, 0.0);
            for (int k = 0; k < nk; ++k)
                if (pb.contains(cands[kept[k]].name)) p[k] = pb.at(cands[kept[k]].name).get<double>();
            IMP::Pointer<ProbePairBenefitTerm> t = new ProbePairBenefitTerm(p);
            sel->add_term(t, w.value("benefit", 0.0));
            out.term_names.push_back("benefit");
        }
        if (w.value("kinetics", 0.0) > 0.0) {
            if (nf < 2 || nf > 4) {
                out.notes.push_back("kinetics needs 2-4 frames as states; the ensemble has " +
                                    std::to_string(nf) + ", so it was left out");
            } else {
                FRETHiddenProcess process(nf);
                const double rate = 1.0 / std::max(opt.value("exchange_ms", 1.0), 1e-6);
                for (int a = 0; a < nf; ++a)
                    for (int b = 0; b < nf; ++b)
                        if (a != b) process.set_rate(a, b, rate);
                FRETDye donor("donor"), acceptor("acceptor");
                donor.add_state("bright", 1.0, 0.8, 4.0);
                acceptor.add_state("bright", 1.0, 0.6, 3.0, 1.0);
                FRETMeasurement m("pair", donor, acceptor, r0_default);
                FRETInstrument instrument(
                        PhotophysicsCrosstalkMatrix({"p"}, {"donor", "acceptor"}, {60.0, 1.0}),
                        PhotophysicsCrosstalkMatrix({"donor", "acceptor"}, {"g", "r"},
                                                    {0.4, 0.03, 0.05, 0.45}), 1, 0.25);
                instrument.set_background(0, 0.5);
                instrument.set_background(1, 0.5);
                m.set_instrument(instrument);
                FRETSimulationOptions so;
                so.n_molecules = opt.value("kinetics_molecules", 200);
                so.duration = 2.0;
                so.seed = opt.value("seed", 11);
                IMP::Pointer<ProbeKineticsTerm> t = new ProbeKineticsTerm(process, m, so, 0.0, 1, 1000.0);
                std::vector<double> d(dist_k);
                for (double& x : d) if (!std::isfinite(x)) x = 1000.0;
                t->add_pairs(d.data(), nf, nk);
                sel->add_term(t, w.value("kinetics", 0.0));
                out.term_names.push_back("kinetics");
            }
        }
        if (out.term_names.empty()) IMP_THROW("every term has weight 0", ValueException);
        int* ou = nullptr; int nou = 0; double* ol = nullptr; int nol = 0;
        sel->select(by_sites ? max_sites : max_pairs, by_sites, &ou, &nou, &ol, &nol);
        const std::vector<int> units = take_view(ou, nou);
        take_view(ol, nol);
        if (by_sites) out.selected_sites = units;
        for (int k : sel->get_selected_pairs()) out.selected.push_back(kept[k]);
        double* tl = nullptr; int tr = 0, tc = 0;
        sel->get_term_losses(&tl, &tr, &tc);
        out.term_losses = take_view(tl, tr * tc);
        const int nt = (int) out.term_names.size();
        for (int step = 0; nt && step < (int) out.term_losses.size() / nt; ++step)
            out.expected_rmsd.push_back(i_res >= 0 ? out.term_losses[(std::size_t) step * nt + i_res] *
                                                     out.initial_rmsd : nan);
    }

    // the chosen network as an fps.json: to measure, then to screen
    nlohmann::json plan = doc;
    nlohmann::json used = nlohmann::json::object(), distances = nlohmann::json::object();
    nlohmann::json names = nlohmann::json::array();
    const std::string type = (ms == "E" || ms == "RDAMeanE") ? "RDAMeanE" : (ms == "RDAMean" ? "RDAMean" : "Rmp");
    for (int c : out.selected) {
        const Cand& cd = cands[c];
        const std::string& p1 = out.position_names[cd.a];
        const std::string& p2 = out.position_names[cd.b];
        used[p1] = positions.at(p1);
        used[p2] = positions.at(p2);
        double d0 = state_distance[c];   // frame 0
        distances[cd.name] = {{"position1_name", p1}, {"position2_name", p2},
                              {"distance_type", type}, {"Forster_radius", cd.r0},
                              {"distance", std::isfinite(d0) ? d0 : -1.0},
                              {"error_neg", -1.0}, {"error_pos", -1.0}};
        names.push_back(cd.name);
    }
    plan["Positions"] = used;
    plan["Distances"] = distances;
    plan.erase("Mean FRET Efficiencies");
    plan["\xcf\x87\xc2\xb2"] = {{"selected", {{"distances", names}, {"maximum_NaNs_allowed", 0},
                                              {"penalty_NaN", 0.0}}}};
    out.fps_json = plan.dump(1);
    return out;
}

IMPBFF_END_NAMESPACE
