/**
 * \file LabelizerFeatures.cpp
 * \brief The structural quantities a label-site score is computed from:
 *        secondary structure, half-sphere exposure, relative solvent
 *        accessibility, residue depth, and an imported conservation grade.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */

#include <IMP/bff/fret/LabelizerFeatures.h>
#include <IMP/bff/probe/ProbeAccessibleVolumeBuilder.h>
#include <IMP/bff/structure/SolventAccessibleSurface.h>
#include <IMP/bff/structure/SolventExcludedSurface.h>
#include <IMP/bff/structure/VdwRadii.h>
#include <IMP/bff/bff_config.h>
#include <IMP/bff/internal/OutputView.h>
#include <IMP/bff/internal/Text.h>
#include <IMP/bff/internal/Cif.h>

#include <IMP/bff/util/IMPCompatibility.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <cctype>
#include <limits>
#include <map>
#include <set>
#include <sstream>

IMPBFF_BEGIN_NAMESPACE

namespace {

// ---------------------------------------------------------------------------
// small vector helpers -- three doubles, no allocation
// ---------------------------------------------------------------------------

struct LfVec {
    double x, y, z;
    LfVec() : x(0), y(0), z(0) {}
    LfVec(double a, double b, double c) : x(a), y(b), z(c) {}
};

inline LfVec lf_at(const std::vector<double>& xyz, int i) {
    return LfVec(xyz[3 * i + 0], xyz[3 * i + 1], xyz[3 * i + 2]);
}
inline LfVec lf_sub(const LfVec& a, const LfVec& b) {
    return LfVec(a.x - b.x, a.y - b.y, a.z - b.z);
}
inline LfVec lf_add(const LfVec& a, const LfVec& b) {
    return LfVec(a.x + b.x, a.y + b.y, a.z + b.z);
}
inline LfVec lf_scale(const LfVec& a, double s) {
    return LfVec(a.x * s, a.y * s, a.z * s);
}
inline double lf_dot(const LfVec& a, const LfVec& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline LfVec lf_cross(const LfVec& a, const LfVec& b) {
    return LfVec(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                 a.x * b.y - a.y * b.x);
}
inline double lf_norm(const LfVec& a) { return std::sqrt(lf_dot(a, a)); }
inline LfVec lf_unit(const LfVec& a) {
    const double n = lf_norm(a);
    return n > 1e-12 ? lf_scale(a, 1.0 / n) : LfVec(0, 0, 0);
}
inline double lf_dist(const LfVec& a, const LfVec& b) {
    return lf_norm(lf_sub(a, b));
}

std::string lf_strip(const std::string& s) {
    std::size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    std::size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

// ---------------------------------------------------------------------------
// a uniform grid, so the surface work is not quadratic
// ---------------------------------------------------------------------------

//! Bucket points on a lattice of the query cutoff, and walk the 27 neighbours.
class LfGrid {
public:
    LfGrid(const std::vector<double>& pts, double cell)
        : pts_(pts), cell_(cell > 1e-6 ? cell : 1.0) {
        const std::size_t n = pts.size() / 3;
        if (n == 0) return;
        lo_ = lf_at(pts, 0);
        LfVec hi = lo_;
        for (std::size_t i = 1; i < n; ++i) {
            const LfVec p = lf_at(pts, static_cast<int>(i));
            lo_.x = std::min(lo_.x, p.x); hi.x = std::max(hi.x, p.x);
            lo_.y = std::min(lo_.y, p.y); hi.y = std::max(hi.y, p.y);
            lo_.z = std::min(lo_.z, p.z); hi.z = std::max(hi.z, p.z);
        }
        nx_ = std::max(1, static_cast<int>((hi.x - lo_.x) / cell_) + 1);
        ny_ = std::max(1, static_cast<int>((hi.y - lo_.y) / cell_) + 1);
        nz_ = std::max(1, static_cast<int>((hi.z - lo_.z) / cell_) + 1);
        cells_.resize(static_cast<std::size_t>(nx_) * ny_ * nz_);
        for (std::size_t i = 0; i < n; ++i) {
            cells_[index(lf_at(pts, static_cast<int>(i)))].push_back(
                    static_cast<int>(i));
        }
    }

    //! Indices of every point within \p r of \p q, appended to \p out.
    void within(const LfVec& q, double r, std::vector<int>& out) const {
        out.clear();
        if (cells_.empty()) return;
        const double r2 = r * r;
        int cx, cy, cz;
        coords(q, cx, cy, cz);
        const int span = static_cast<int>(r / cell_) + 1;
        for (int i = std::max(0, cx - span); i <= std::min(nx_ - 1, cx + span); ++i)
            for (int j = std::max(0, cy - span); j <= std::min(ny_ - 1, cy + span); ++j)
                for (int k = std::max(0, cz - span); k <= std::min(nz_ - 1, cz + span); ++k) {
                    const std::vector<int>& c =
                            cells_[(static_cast<std::size_t>(i) * ny_ + j) * nz_ + k];
                    for (std::size_t m = 0; m < c.size(); ++m) {
                        if (lf_dot(lf_sub(q, lf_at(pts_, c[m])),
                                   lf_sub(q, lf_at(pts_, c[m]))) < r2) {
                            out.push_back(c[m]);
                        }
                    }
                }
    }

    //! Squared distance to the nearest point, growing the search until one is
    //! found. Returns a large number when the grid is empty.
    double nearest2(const LfVec& q) const {
        if (cells_.empty()) return 1e30;
        double best = 1e30;
        std::vector<int> hit;
        for (double r = cell_; r < 1e4; r *= 2.0) {
            within(q, r, hit);
            for (std::size_t m = 0; m < hit.size(); ++m) {
                const LfVec d = lf_sub(q, lf_at(pts_, hit[m]));
                best = std::min(best, lf_dot(d, d));
            }
            // A hit inside r is only certainly the nearest once the search
            // radius covers it; one more doubling is enough to be sure.
            if (best < r * r) {
                within(q, std::sqrt(best) + cell_, hit);
                for (std::size_t m = 0; m < hit.size(); ++m) {
                    const LfVec d = lf_sub(q, lf_at(pts_, hit[m]));
                    best = std::min(best, lf_dot(d, d));
                }
                return best;
            }
        }
        return best;
    }

private:
    void coords(const LfVec& q, int& cx, int& cy, int& cz) const {
        cx = std::min(nx_ - 1, std::max(0, static_cast<int>((q.x - lo_.x) / cell_)));
        cy = std::min(ny_ - 1, std::max(0, static_cast<int>((q.y - lo_.y) / cell_)));
        cz = std::min(nz_ - 1, std::max(0, static_cast<int>((q.z - lo_.z) / cell_)));
    }
    std::size_t index(const LfVec& q) const {
        int cx, cy, cz;
        coords(q, cx, cy, cz);
        return (static_cast<std::size_t>(cx) * ny_ + cy) * nz_ + cz;
    }

    const std::vector<double>& pts_;
    double cell_;
    LfVec lo_;
    int nx_, ny_, nz_;
    std::vector<std::vector<int> > cells_;
};

}  // namespace

// ---------------------------------------------------------------------------
// The residue view
// ---------------------------------------------------------------------------

const std::vector<std::string>& labelizer_standard_residues() {
    static const std::vector<std::string> names = [] {
        const char* n[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU",
                             "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE",
                             "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
        return std::vector<std::string>(n, n + 20);
    }();
    return names;
}

std::string labelizer_residue_key(const std::string& chain, int seq_id,
                                  const std::string& insertion_code) {
    std::ostringstream os;
    os << chain << seq_id << insertion_code;
    return os.str();
}

bool labelizer_residue_follows(const LabelizerResidue& previous, const LabelizerResidue& r) {
    if (r.chain != previous.chain) return false;
    if (r.seq_id == previous.seq_id + 1) return true;
    return r.seq_id == previous.seq_id && r.insertion_code > previous.insertion_code;
}

LabelizerStructure labelizer_read_structure(const std::string& pdb_path, bool protein_only,
                              int model) {
    const std::vector<PDBAtomRecord> records = read_pdb_records(pdb_path);
    if (records.empty()) {
        IMP_THROW("labelizer_read_structure: no coordinates in " << pdb_path,
                  IOException);
    }

    // read_pdb_records() does not honour MODEL/ENDMDL -- it returns every
    // ATOM record in the file, so a 20-model NMR entry arrives twenty times
    // over. The models repeat the same atoms in the same order, so a model
    // boundary is the point at which the first record's identity recurs.
    // Splitting here rather than adding a second parser keeps one PDB reader
    // in the package, which is the point of PRD-117's consolidation.
    std::vector<std::size_t> starts;
    starts.push_back(0);
    for (std::size_t i = 1; i < records.size(); ++i) {
        if (records[i].chain == records[0].chain &&
            records[i].resseq == records[0].resseq &&
            records[i].insertion_code == records[0].insertion_code &&
            records[i].atom_name == records[0].atom_name) {
            starts.push_back(i);
        }
    }
    starts.push_back(records.size());
    const int n_models = static_cast<int>(starts.size()) - 1;
    if (model < 0 || model >= n_models) {
        IMP_THROW("labelizer_read_structure: " << pdb_path << " has " << n_models
                  << " model(s); model " << model << " was asked for",
                  ValueException);
    }
    const std::size_t first = starts[model], last = starts[model + 1];

    std::set<std::string> standard(labelizer_standard_residues().begin(),
                                   labelizer_standard_residues().end());

    LabelizerStructure s;
    std::string cur_chain, cur_icode;
    int cur_seq = 0;
    bool have_residue = false;
    for (std::size_t i = first; i < last; ++i) {
        const PDBAtomRecord& r = records[i];
        const std::string res = lf_strip(r.res_name);
        const std::string name = lf_strip(r.atom_name);
        const std::string het_flag =
                !r.hetatm ? " " : (res == "HOH" || res == "WAT") ? "W" : "H_" + res;
        if (protein_only && standard.find(res) == standard.end()) {
            // Not a residue here, but part of what surrounds the residues:
            // ligands, ions, nucleic acids, modified residues, waters.
            s.environment_xyz.push_back(r.x);
            s.environment_xyz.push_back(r.y);
            s.environment_xyz.push_back(r.z);
            s.environment_radius.push_back(msms_atom_radius(res, name, r.element, het_flag));
            s.environment_comp_id.push_back(res);
            continue;
        }

        // A new residue at a new chain, number or insertion code: 52, 52A
        // and 52B are three residues.
        if (!have_residue || r.chain != cur_chain || r.resseq != cur_seq ||
            r.insertion_code != cur_icode) {
            LabelizerResidue nr;
            nr.chain = r.chain;
            nr.seq_id = r.resseq;
            nr.insertion_code = r.insertion_code;
            nr.comp_id = res;
            s.residues.push_back(nr);
            cur_chain = r.chain;
            cur_seq = r.resseq;
            cur_icode = r.insertion_code;
            have_residue = true;
        }
        const int idx = static_cast<int>(s.vdw.size());
        s.xyz.push_back(r.x);
        s.xyz.push_back(r.y);
        s.xyz.push_back(r.z);
        s.vdw.push_back(r.vdw_radius);
        s.bfactor.push_back(r.bfactor);
        s.ses_radius.push_back(msms_atom_radius(res, name, r.element, het_flag));
        s.atom_name.push_back(name);

        LabelizerResidue& cr = s.residues.back();
        cr.atoms.push_back(idx);
        if (name == "N") cr.n = idx;
        else if (name == "CA") cr.ca = idx;
        else if (name == "C") cr.c = idx;
        else if (name == "O") cr.o = idx;
        else if (name == "CB") cr.cb = idx;
    }
    return s;
}

// ---------------------------------------------------------------------------
// What a HETATM residue is: part of the chain, or its environment
// ---------------------------------------------------------------------------

bool labelizer_is_water(const std::string& comp_id) {
    const std::string c = lf_strip(comp_id);
    return c == "HOH" || c == "WAT" || c == "DOD";
}

const std::vector<std::string>& labelizer_ion_names() {
    // wwPDB chemical component dictionary (2026-12): one-atom components of a
    // metal or a halogen named as an ion. Polyatomic ions are ligands.
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v = {
            // alkali, alkaline earth
            "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA",
            // transition metals (and their other oxidation states)
            "MN", "MN3", "FE", "FE2", "CO", "3CO", "NI", "3NI", "CU", "CU1", "ZN", "CD",
            "HG", "AG", "AU", "AU3", "PT", "PD", "IR", "IR3", "OS", "RU", "RH", "RH3",
            "CR", "V", "W", "ZR", "Y1",
            // post-transition metals
            "AL", "GA", "IN", "TL", "PB", "SN",
            // lanthanides
            "LA", "CE", "PR", "ND", "SM", "EU", "EU3", "GD", "TB", "DY", "HO", "ER",
            "TM", "YB", "LU",
            // halides
            "F", "CL", "BR", "IOD"};
        std::sort(v.begin(), v.end());
        return v;
    }();
    return names;
}

bool labelizer_is_ion(const std::string& comp_id) {
    const std::vector<std::string>& names = labelizer_ion_names();
    return std::binary_search(names.begin(), names.end(), lf_strip(comp_id));
}

std::string labelizer_modified_residue_parent(const std::string& comp_id) {
    // _chem_comp.mon_nstd_parent_comp_id of the wwPDB chemical component
    // dictionary (2026-12), for the modifications deposited most often.
    static const std::map<std::string, std::string> parent = [] {
        const char* pairs[][2] = {
                {"MSE", "MET"}, {"MSO", "MET"}, {"FME", "MET"}, {"CXM", "MET"},
                {"CSO", "CYS"}, {"CSD", "CYS"}, {"CSX", "CYS"}, {"CME", "CYS"},
                {"OCS", "CYS"}, {"CAS", "CYS"}, {"SCH", "CYS"}, {"SMC", "CYS"},
                {"SEP", "SER"}, {"SAC", "SER"}, {"TPO", "THR"}, {"PTR", "TYR"},
                {"TYS", "TYR"}, {"MLY", "LYS"}, {"MLZ", "LYS"}, {"M3L", "LYS"},
                {"ALY", "LYS"}, {"KCX", "LYS"}, {"LLP", "LYS"}, {"HYP", "PRO"},
                {"NEP", "HIS"}, {"HIC", "HIS"}, {"CGU", "GLU"}, {"PCA", "GLN"},
                {"MEN", "ASN"}, {"AIB", "ALA"}, {"ABA", "ALA"}, {"NLE", "LEU"}};
        std::map<std::string, std::string> m;
        for (std::size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); ++i)
            m[pairs[i][0]] = pairs[i][1];
        const std::vector<std::string>& aa = labelizer_standard_residues();
        for (std::size_t i = 0; i < aa.size(); ++i) m[aa[i]] = aa[i];
        const char* nucleotides[] = {"A", "C", "G", "U", "DA", "DC", "DG", "DT"};
        for (std::size_t i = 0; i < 8; ++i) m[nucleotides[i]] = nucleotides[i];
        return m;
    }();
    std::string c = lf_strip(comp_id);
    std::transform(c.begin(), c.end(), c.begin(), ::toupper);
    const std::map<std::string, std::string>::const_iterator it = parent.find(c);
    return it == parent.end() ? std::string() : it->second;
}

namespace {

//! What a structure file records about its polymers.
struct PolymerRecords {
    //! (chain, number, insertion code, name) -> the parents its records name
    std::map<std::string, std::set<std::string> > modified;
    //! chain -> the residue names of its sequence
    std::map<std::string, std::set<std::string> > sequence;
    std::string modified_rule, sequence_rule;
};

std::string polymer_key(const std::string& chain, int seq_id, const std::string& icode,
                        const std::string& comp_id) {
    std::ostringstream os;
    os << chain << '\t' << seq_id << '\t' << icode << '\t' << comp_id;
    return os.str();
}

void read_pdb_polymer_records(const std::string& path, PolymerRecords* out) {
    out->modified_rule = "MODRES";
    out->sequence_rule = "SEQRES";
    std::ifstream in(path.c_str());
    if (!in) IMP_THROW("labelizer_polymer_residues: cannot read " << path, IOException);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line[line.size() - 1] == '\r') line.erase(line.size() - 1);
        if (line.compare(0, 6, "MODRES") == 0 && line.size() >= 27) {
            // resName 13-15, chainID 17, seqNum 19-22, iCode 23, stdRes 25-27
            const std::string comp = lf_strip(line.substr(12, 3));
            const std::string chain = lf_strip(line.substr(16, 1));
            const int seq = std::atoi(line.substr(18, 4).c_str());
            const std::string icode = lf_strip(line.substr(22, 1));
            const std::string parent = lf_strip(line.substr(24, 3));
            out->modified[polymer_key(chain, seq, icode, comp)].insert(parent);
        } else if (line.compare(0, 6, "SEQRES") == 0 && line.size() >= 12) {
            // chainID 12, residue names from column 20, four columns each
            const std::string chain = lf_strip(line.substr(11, 1));
            std::set<std::string>& names = out->sequence[chain];
            for (std::size_t c = 19; c < line.size(); c += 4) {
                const std::string name = lf_strip(line.substr(c, 3));
                if (!name.empty()) names.insert(name);
            }
        } else if (line.compare(0, 6, "ATOM  ") == 0 || line.compare(0, 6, "HETATM") == 0) {
            break;   // the records that describe the polymers come first
        }
    }
}

struct ModResidueRows {
    ihm_keyword *asym, *seq, *icode, *comp, *label_comp, *parent;
    PolymerRecords* out;
    static void callback(ihm_reader*, int, void* data, ihm_error**) {
        ModResidueRows* r = static_cast<ModResidueRows*>(data);
        std::string comp = internal::txt(r->comp);
        if (comp.empty()) comp = internal::txt(r->label_comp);
        int seq = 0;
        std::string ignored;
        internal::residue_number_and_insertion_code(internal::txt(r->seq), &seq, &ignored);
        r->out->modified[polymer_key(internal::txt(r->asym), seq, internal::txt(r->icode),
                                     comp)].insert(internal::txt(r->parent));
    }
};

struct EntityPolyRows {
    ihm_keyword *entity, *strands;
    std::map<std::string, std::string>* strand_ids;
    static void callback(ihm_reader*, int, void* data, ihm_error**) {
        EntityPolyRows* r = static_cast<EntityPolyRows*>(data);
        (*r->strand_ids)[internal::txt(r->entity)] = internal::txt(r->strands);
    }
};

struct EntityPolySeqRows {
    ihm_keyword *entity, *mon;
    std::map<std::string, std::set<std::string> >* names;
    static void callback(ihm_reader*, int, void* data, ihm_error**) {
        EntityPolySeqRows* r = static_cast<EntityPolySeqRows*>(data);
        (*r->names)[internal::txt(r->entity)].insert(internal::txt(r->mon));
    }
};

void read_mmcif_polymer_records(const std::string& path, PolymerRecords* out) {
    out->modified_rule = "pdbx_struct_mod_residue";
    out->sequence_rule = "entity_poly_seq";
    FILE* fh = std::fopen(path.c_str(), "r");
    if (!fh) IMP_THROW("labelizer_polymer_residues: cannot read " << path, IOException);
    std::map<std::string, std::string> strand_ids;            // entity -> "A,B"
    std::map<std::string, std::set<std::string> > entity_names;  // entity -> names

    ihm_file* ifile = ihm_file_new_from_fd(fileno(fh));
    ihm_reader* reader = ihm_reader_new(ifile, false);
    ModResidueRows mod;
    mod.out = out;
    ihm_category* c = ihm_category_new(reader, "_pdbx_struct_mod_residue",
                                       ModResidueRows::callback, NULL, NULL, &mod, NULL);
    mod.asym = ihm_keyword_str_new(c, "auth_asym_id");
    mod.seq = ihm_keyword_str_new(c, "auth_seq_id");
    mod.icode = ihm_keyword_str_new(c, "pdb_ins_code");
    mod.comp = ihm_keyword_str_new(c, "auth_comp_id");
    mod.label_comp = ihm_keyword_str_new(c, "label_comp_id");
    mod.parent = ihm_keyword_str_new(c, "parent_comp_id");
    EntityPolyRows poly;
    poly.strand_ids = &strand_ids;
    c = ihm_category_new(reader, "_entity_poly", EntityPolyRows::callback, NULL, NULL,
                         &poly, NULL);
    poly.entity = ihm_keyword_str_new(c, "entity_id");
    poly.strands = ihm_keyword_str_new(c, "pdbx_strand_id");
    EntityPolySeqRows seq;
    seq.names = &entity_names;
    c = ihm_category_new(reader, "_entity_poly_seq", EntityPolySeqRows::callback, NULL,
                         NULL, &seq, NULL);
    seq.entity = ihm_keyword_str_new(c, "entity_id");
    seq.mon = ihm_keyword_str_new(c, "mon_id");

    bool more = false;
    ihm_error* err = NULL;
    const bool ok = ihm_read_file(reader, &more, &err);
    const std::string message = !ok && err && err->msg ? err->msg : "parse failed";
    if (err) ihm_error_free(err);
    ihm_reader_free(reader);
    std::fclose(fh);
    if (!ok) IMP_THROW("labelizer_polymer_residues: reading " << path << ": " << message,
                       IOException);

    for (std::map<std::string, std::string>::const_iterator e = strand_ids.begin();
         e != strand_ids.end(); ++e) {
        std::stringstream strands(e->second);
        std::string chain;
        while (std::getline(strands, chain, ',')) {
            chain = lf_strip(chain);
            if (chain.empty()) continue;
            const std::set<std::string>& names = entity_names[e->first];
            out->sequence[chain].insert(names.begin(), names.end());
        }
    }
}

bool lf_atom_xyz(const LabelizerStructure& s, int atom, LfVec* out) {
    if (atom < 0 || 3 * static_cast<std::size_t>(atom) + 2 >= s.xyz.size()) return false;
    *out = lf_at(s.xyz, atom);
    return true;
}

}  // namespace

std::vector<LabelizerPolymerResidue> labelizer_polymer_residues(
        const LabelizerStructure& s, const std::vector<int>& candidates,
        const std::string& path, double peptide_bond_tolerance) {
    PolymerRecords records;
    if (!path.empty()) {
        std::string ext;
        const std::size_t dot = path.find_last_of('.');
        if (dot != std::string::npos) ext = path.substr(dot);
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".cif" || ext == ".mmcif")
            read_mmcif_polymer_records(path, &records);
        else
            read_pdb_polymer_records(path, &records);
    }
    const double peptide_bond = 1.33;
    std::vector<LabelizerPolymerResidue> out;
    out.reserve(candidates.size());
    for (std::size_t k = 0; k < candidates.size(); ++k) {
        const int i = candidates[k];
        if (i < 0 || i >= static_cast<int>(s.residues.size())) {
            IMP_THROW("labelizer_polymer_residues: candidate " << i << " of "
                      << s.residues.size() << " residues", ValueException);
        }
        const LabelizerResidue& r = s.residues[i];
        LabelizerPolymerResidue p;
        p.chain = r.chain;
        p.seq_id = r.seq_id;
        p.insertion_code = r.insertion_code;
        p.comp_id = lf_strip(r.comp_id);

        std::map<std::string, std::set<std::string> >::const_iterator m =
                records.modified.find(
                        polymer_key(lf_strip(p.chain), p.seq_id, lf_strip(p.insertion_code),
                                    p.comp_id));
        std::map<std::string, std::set<std::string> >::const_iterator q =
                records.sequence.find(lf_strip(p.chain));
        if (m != records.modified.end()) {
            // 1. the residue's own record
            p.polymer = true;
            p.rule = records.modified_rule;
            if (m->second.size() == 1) {
                p.parent_comp_id = *m->second.begin();
            } else {
                p.rule += " (parents";
                for (std::set<std::string>::const_iterator it = m->second.begin();
                     it != m->second.end(); ++it)
                    p.rule += " " + *it;
                p.rule += ")";
            }
        } else if (q != records.sequence.end()) {
            // 2. the chain's sequence
            p.polymer = q->second.count(p.comp_id) > 0;
            p.rule = (p.polymer ? "" : "not in ") + records.sequence_rule;
            if (p.polymer) p.parent_comp_id = labelizer_modified_residue_parent(p.comp_id);
        } else {
            // 3. no record of the chain: a peptide bond to a residue of it
            LfVec n, c, other;
            const bool has_n = lf_atom_xyz(s, r.n, &n);
            const bool has_c = lf_atom_xyz(s, r.c, &c);
            for (std::size_t j = 0; j < s.residues.size() && !p.polymer; ++j) {
                if (static_cast<int>(j) == i || s.residues[j].chain != r.chain) continue;
                if (has_n && lf_atom_xyz(s, s.residues[j].c, &other) &&
                    std::fabs(lf_norm(lf_sub(n, other)) - peptide_bond) <= peptide_bond_tolerance)
                    p.polymer = true;
                if (has_c && lf_atom_xyz(s, s.residues[j].n, &other) &&
                    std::fabs(lf_norm(lf_sub(c, other)) - peptide_bond) <= peptide_bond_tolerance)
                    p.polymer = true;
            }
            p.rule = p.polymer ? "peptide bond" : "not in peptide bond";
            if (p.polymer) p.parent_comp_id = labelizer_modified_residue_parent(p.comp_id);
        }
        out.push_back(p);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

namespace {

//! The Cbeta of a residue, real or virtual. Returns false when unplaceable.
bool lf_cbeta(const LabelizerStructure& s, int ri, LfVec& out) {
    const LabelizerResidue& r = s.residues[ri];
    if (r.cb >= 0) {
        out = lf_at(s.xyz, r.cb);
        return true;
    }
    if (r.ca < 0 || r.n < 0 || r.c < 0) return false;
    // Bio.PDB.HSExposure's glycine construction, as fret_score.py:293 uses it:
    // the N vector centred on CA, rotated -120 degrees about the CA->C axis.
    const LfVec ca = lf_at(s.xyz, r.ca);
    const LfVec n = lf_sub(lf_at(s.xyz, r.n), ca);
    const LfVec axis = lf_unit(lf_sub(lf_at(s.xyz, r.c), ca));
    const double theta = -120.0 * M_PI / 180.0;
    const double ct = std::cos(theta), st = std::sin(theta);
    // Rodrigues' rotation of n about axis by theta.
    const LfVec rot = lf_add(lf_add(lf_scale(n, ct), lf_scale(lf_cross(axis, n), st)),
                             lf_scale(axis, lf_dot(axis, n) * (1.0 - ct)));
    out = lf_add(ca, rot);
    return true;
}

}  // namespace

void labelizer_cbeta_position(const LabelizerStructure& s, int residue, double** out_view,
                       int* n_out_view) {
    LfVec cb;
    if (residue < 0 || residue >= static_cast<int>(s.residues.size()) ||
        !lf_cbeta(s, residue, cb)) {
        internal::new_double_view(0, out_view, n_out_view);
        return;
    }
    double* b = internal::new_double_view(3, out_view, n_out_view);
    if (b) { b[0] = cb.x; b[1] = cb.y; b[2] = cb.z; }
}

void labelizer_half_sphere_exposure(const LabelizerStructure& s, double radius,
                             double** out_view, int* n_out_view) {
    const std::size_t nr = s.residues.size();
    double* out = internal::new_double_view(2 * nr, out_view, n_out_view);
    if (!out || nr == 0) return;

    // The CA positions, so the neighbour search is over residues not atoms.
    std::vector<double> ca_xyz;
    std::vector<int> ca_res;
    ca_xyz.reserve(3 * nr);
    for (std::size_t i = 0; i < nr; ++i) {
        if (s.residues[i].ca < 0) continue;
        const LfVec p = lf_at(s.xyz, s.residues[i].ca);
        ca_xyz.push_back(p.x); ca_xyz.push_back(p.y); ca_xyz.push_back(p.z);
        ca_res.push_back(static_cast<int>(i));
    }
    LfGrid grid(ca_xyz, radius);
    std::vector<int> hit;

    for (std::size_t i = 0; i < nr; ++i) {
        const LabelizerResidue& r = s.residues[i];
        LfVec cb;
        if (r.ca < 0 || !lf_cbeta(s, static_cast<int>(i), cb)) continue;
        const LfVec ca = lf_at(s.xyz, r.ca);
        const LfVec dir = lf_unit(lf_sub(cb, ca));
        grid.within(ca, radius, hit);
        double up = 0.0, down = 0.0;
        for (std::size_t k = 0; k < hit.size(); ++k) {
            const int rj = ca_res[hit[k]];
            if (rj == static_cast<int>(i)) continue;
            const LfVec d = lf_sub(lf_at(ca_xyz, hit[k]), ca);
            if (lf_dot(d, dir) > 0.0) up += 1.0; else down += 1.0;
        }
        out[2 * i + 0] = up;
        out[2 * i + 1] = down;
    }
}

// ---------------------------------------------------------------------------
// Biopython-compatible geometry: HSExposureCB and the NeighborSearch mean
// ---------------------------------------------------------------------------

// No FMA contraction below: these must round where NumPy and Biopython's
// kdtrees.c round, once per multiply and once per add. Scoped, because IMP
// compiles bff as one unity translation unit: clang's pragma sits at the top
// of each function body; GCC's is pushed here and popped after the last one.
#if defined(__clang__)
#define IMPBFF_LABELIZER_NO_FMA _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#define IMPBFF_LABELIZER_NO_FMA
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#else
#define IMPBFF_LABELIZER_NO_FMA
#endif

// Named, not anonymous: IMP compiles bff as one unity translation unit.
namespace labelizer_bio_detail {

struct V3 { double x, y, z; };

inline bool finite3(const double* p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

// Vector.norm(): np.sqrt(sum(a * a)) -- Python's sum, left to right from 0.
inline double bio_norm(const V3& a) {
    IMPBFF_LABELIZER_NO_FMA
    const double xx = a.x * a.x, yy = a.y * a.y, zz = a.z * a.z;
    return std::sqrt((xx + yy) + zz);
}

// Vector.__mul__: sum(a * b).
inline double bio_dot(const V3& a, const V3& b) {
    IMPBFF_LABELIZER_NO_FMA
    const double xx = a.x * b.x, yy = a.y * b.y, zz = a.z * b.z;
    return (xx + yy) + zz;
}

// is_aa(residue, standard=True): f"{name:<3s}".upper() in protein_letters_3to1.
bool bio_is_standard_aa(const std::string& name) {
    static const char* const aa[] = {
            "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
    std::string s = name;
    while (s.size() < 3) s.push_back(' ');
    for (std::size_t i = 0; i < s.size(); ++i) {
        s[i] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[i])));
    }
    for (std::size_t i = 0; i < 20; ++i) {
        if (s == aa[i]) return true;
    }
    return false;
}

// Atom.__sub__ on float32 coordinates: diff, dot, sqrt all in float32; the
// comparison with the Python float 4.3 is then exact either way (float32(4.3)
// rounds up, so f < 4.3 <=> f < float32(4.3)).
inline bool bio_ca_close(const double* a, const double* b, double radius) {
    IMPBFF_LABELIZER_NO_FMA
    const float dx = static_cast<float>(a[0]) - static_cast<float>(b[0]);
    const float dy = static_cast<float>(a[1]) - static_cast<float>(b[1]);
    const float dz = static_cast<float>(a[2]) - static_cast<float>(b[2]);
    const float xx = dx * dx, yy = dy * dy, zz = dz * dz;
    const float d = std::sqrt((xx + yy) + zz);
    return static_cast<double>(d) < radius;
}

// HSExposure._get_gly_cb_vector: N - CA rotated by -120 degrees about C - CA
// (vectors.rotaxis2m, then left_multiply = np.dot(rot, n)), left at the origin.
V3 bio_gly_cb_vector(const double* n, const double* ca, const double* c) {
    IMPBFF_LABELIZER_NO_FMA
    const V3 nv = {n[0] - ca[0], n[1] - ca[1], n[2] - ca[2]};
    V3 cv = {c[0] - ca[0], c[1] - ca[1], c[2] - ca[2]};
    const double theta = (-M_PI * 120.0) / 180.0;
    const double cn = bio_norm(cv);
    if (cn != 0.0) { cv.x = cv.x / cn; cv.y = cv.y / cn; cv.z = cv.z / cn; }
    const double cs = std::cos(theta), sn = std::sin(theta), t = 1 - cs;
    const double x = cv.x, y = cv.y, z = cv.z;
    double r[3][3];
    r[0][0] = t * x * x + cs; r[0][1] = t * x * y - sn * z; r[0][2] = t * x * z + sn * y;
    r[1][0] = t * x * y + sn * z; r[1][1] = t * y * y + cs; r[1][2] = t * y * z - sn * x;
    r[2][0] = t * x * z - sn * y; r[2][1] = t * y * z + sn * x; r[2][2] = t * z * z + cs;
    V3 out;
    double* o[3] = {&out.x, &out.y, &out.z};
    for (int i = 0; i < 3; ++i) {
        const double a = r[i][0] * nv.x, b = r[i][1] * nv.y, d = r[i][2] * nv.z;
        *o[i] = (a + b) + d;
    }
    return out;
}

}  // namespace labelizer_bio_detail

void labelizer_half_sphere_exposure_cb(
        const std::vector<std::string>& chain_ids,
        const std::vector<std::string>& residue_names,
        const double* in_backbone, int n_backbone, int n_backbone_cols,
        const double* in_ca_alt, int n_ca_alt, int n_ca_alt_cols,
        const int* in_ca_alt_residue, int n_ca_alt_residue,
        double radius,
        int** out_hse, int* n_hse_rows, int* n_hse_cols) {
    IMPBFF_LABELIZER_NO_FMA
    using namespace labelizer_bio_detail;
    const int n = n_backbone;
    if (n_backbone_cols != 12) {
        IMP_THROW("labelizer_half_sphere_exposure_cb: backbone must be (n, 12) "
                  "N CA C CB, got " << n_backbone_cols << " columns",
                  ValueException);
    }
    if (static_cast<int>(chain_ids.size()) != n ||
        static_cast<int>(residue_names.size()) != n) {
        IMP_THROW("labelizer_half_sphere_exposure_cb: " << chain_ids.size()
                  << " chain ids and " << residue_names.size()
                  << " residue names for " << n << " residues", ValueException);
    }
    if (n_ca_alt > 0 && n_ca_alt_cols != 3) {
        IMP_THROW("labelizer_half_sphere_exposure_cb: alternate CAs must be (m, 3)",
                  ValueException);
    }
    if (n_ca_alt_residue != n_ca_alt) {
        IMP_THROW("labelizer_half_sphere_exposure_cb: " << n_ca_alt
                  << " alternate CAs but " << n_ca_alt_residue << " residue indices",
                  ValueException);
    }
    int* out = internal::new_int_view(2 * static_cast<std::size_t>(n), out_hse,
                                      n_hse_rows);
    if (out_hse != nullptr && n_hse_rows != nullptr) {
        *n_hse_rows = out ? n : 0;
        if (n_hse_cols) *n_hse_cols = 2;
    }
    if (!out) return;
    for (int i = 0; i < 2 * n; ++i) out[i] = -1;
    if (n == 0) return;

    const double* bb = in_backbone;
    auto atom = [bb](int r, int k) { return bb + 12 * r + 3 * k; };  // 0 N 1 CA 2 C 3 CB
    auto has = [&](int r, int k) { return finite3(atom(r, k)); };

    // Alternate CA positions per residue (disordered_get_list()).
    std::vector<std::vector<int> > alt(n);
    for (int a = 0; a < n_ca_alt; ++a) {
        const int r = in_ca_alt_residue[a];
        if (r < 0 || r >= n) {
            IMP_THROW("labelizer_half_sphere_exposure_cb: alternate CA " << a
                      << " names residue " << r << " of " << n, IndexException);
        }
        alt[r].push_back(a);
    }
    auto connected = [&](int p, int q) {  // CaPPBuilder._is_connected
        if (!has(p, 1) || !has(q, 1)) return false;
        std::vector<const double*> pl, ql;
        if (alt[q].empty()) ql.push_back(atom(q, 1));
        for (int a : alt[q]) ql.push_back(in_ca_alt + 3 * a);
        if (alt[p].empty()) pl.push_back(atom(p, 1));
        for (int a : alt[p]) pl.push_back(in_ca_alt + 3 * a);
        for (const double* nn : ql)
            for (const double* pp : pl)
                if (bio_ca_close(nn, pp, 4.3)) return true;
        return false;
    };
    std::vector<char> accept(n);
    for (int i = 0; i < n; ++i) accept[i] = bio_is_standard_aa(residue_names[i]);

    // _PPBuilder.build_peptides: polypeptides as lists of residue indices.
    std::vector<std::vector<int> > ppl;
    int start = 0;
    while (start < n) {
        int end = start + 1;
        while (end < n && chain_ids[end] == chain_ids[start]) ++end;
        int it = start;
        while (it < end && !accept[it]) ++it;
        if (it < end) {
            int prev = it;
            bool open = false;
            for (int next = it + 1; next < end; ++next) {
                if (accept[prev] && accept[next] && connected(prev, next)) {
                    if (!open) {
                        ppl.push_back(std::vector<int>(1, prev));
                        open = true;
                    }
                    ppl.back().push_back(next);
                } else {
                    open = false;
                }
                prev = next;
            }
        }
        start = end;
    }

    // Every polypeptide CA, in ppl order (all of them have one).
    std::vector<int> members;
    for (const auto& pp : ppl) members.insert(members.end(), pp.begin(), pp.end());

    const double half_pi = M_PI / 2;
    for (const auto& pp : ppl) {
        for (int r2 : pp) {
            V3 pcb;
            bool pcb_none = false;
            if (residue_names[r2] == "GLY") {
                if (has(r2, 0) && has(r2, 2)) {
                    pcb = bio_gly_cb_vector(atom(r2, 0), atom(r2, 1), atom(r2, 2));
                } else {
                    pcb_none = true;
                }
            } else if (has(r2, 3)) {
                const double* cb = atom(r2, 3);
                const double* ca = atom(r2, 1);
                pcb = V3{cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
            } else {
                continue;  // _get_cb returned None: no key
            }
            const double* ca2 = atom(r2, 1);
            int up = 0, down = 0;
            for (int ro : members) {
                if (ro == r2) continue;
                const double* cao = atom(ro, 1);
                const V3 d = {cao[0] - ca2[0], cao[1] - ca2[1], cao[2] - ca2[2]};
                const double dn = bio_norm(d);
                if (!(dn < radius)) continue;
                if (pcb_none) {
                    IMP_THROW("labelizer_half_sphere_exposure_cb: glycine "
                              << chain_ids[r2] << " #" << r2
                              << " lacks N or C and has a neighbour (Biopython "
                              "raises AttributeError here)", ValueException);
                }
                double c = bio_dot(d, pcb) / (dn * bio_norm(pcb));
                if (1 < c) c = 1;                 // min(c, 1)
                const double cc = (c > -1) ? c : -1;  // max(-1, c); NaN -> -1
                if (std::acos(cc) < half_pi) ++up; else ++down;
            }
            out[2 * r2 + 0] = up;
            out[2 * r2 + 1] = down;
        }
    }
}

void labelizer_neighbour_mean(
        const double* in_xyz, int n_atoms, int n_xyz_dim,
        const double* in_points, int n_points, int n_point_dim,
        double radius,
        double** out_mean, int* n_mean_rows, int* n_mean_cols,
        int** out_count, int* n_count) {
    IMPBFF_LABELIZER_NO_FMA
    if ((n_atoms > 0 && n_xyz_dim != 3) || (n_points > 0 && n_point_dim != 3)) {
        IMP_THROW("labelizer_neighbour_mean: coordinates and points must be (n, 3)",
                  ValueException);
    }
    const std::size_t m = n_points > 0 ? static_cast<std::size_t>(n_points) : 0;
    double* mean = internal::new_double_view(3 * m, out_mean, n_mean_rows);
    if (out_mean != nullptr && n_mean_rows != nullptr) {
        *n_mean_rows = mean ? static_cast<int>(m) : 0;
        if (n_mean_cols) *n_mean_cols = 3;
    }
    int* count = internal::new_int_view(m, out_count, n_count);
    if (!mean || !count) return;

    // Atoms bucketed on a lattice of the radius; each query gathers the
    // candidates of its 27 cells, keeps those Biopython's KD-tree keeps, and
    // sums them in ascending atom index whatever order the cells gave them.
    const double cell = radius > 1e-6 ? radius : 1.0;
    double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
    for (int i = 0; i < n_atoms; ++i) {
        for (int k = 0; k < 3; ++k) {
            const double v = in_xyz[3 * i + k];
            if (i == 0 || v < lo[k]) lo[k] = v;
            if (i == 0 || v > hi[k]) hi[k] = v;
        }
    }
    int dim[3];
    for (int k = 0; k < 3; ++k) {
        dim[k] = std::max(1, std::min(1024, static_cast<int>((hi[k] - lo[k]) / cell) + 1));
    }
    auto cell_of = [&](double v, int k) {
        int c = static_cast<int>(std::floor((v - lo[k]) / cell));
        return std::max(0, std::min(dim[k] - 1, c));
    };
    std::vector<std::vector<int> > cells(
            static_cast<std::size_t>(dim[0]) * dim[1] * dim[2]);
    for (int i = 0; i < n_atoms; ++i) {
        const double* p = in_xyz + 3 * i;
        cells[(static_cast<std::size_t>(cell_of(p[0], 0)) * dim[1] +
               cell_of(p[1], 1)) * dim[2] + cell_of(p[2], 2)].push_back(i);
    }
    const double r2 = radius * radius;
    std::vector<int> hit;
    for (std::size_t q = 0; q < m; ++q) {
        const double* c = in_points + 3 * q;
        hit.clear();
        if (n_atoms > 0 && labelizer_bio_detail::finite3(c)) {
            int c0[3], c1[3];
            for (int k = 0; k < 3; ++k) {
                c0[k] = cell_of(c[k] - radius, k);
                c1[k] = cell_of(c[k] + radius, k);
            }
            for (int i = c0[0]; i <= c1[0]; ++i)
                for (int j = c0[1]; j <= c1[1]; ++j)
                    for (int k = c0[2]; k <= c1[2]; ++k) {
                        const std::vector<int>& b =
                                cells[(static_cast<std::size_t>(i) * dim[1] + j) * dim[2] + k];
                        for (int a : b) {
                            const double* p = in_xyz + 3 * a;
                            // kdtrees.c KDTree_dist: sum += dif*dif from 0
                            double sum = 0;
                            for (int d = 0; d < 3; ++d) {
                                const double dif = c[d] - p[d];
                                const double sq = dif * dif;
                                sum = sum + sq;
                            }
                            if (sum <= r2) hit.push_back(a);
                        }
                    }
            std::sort(hit.begin(), hit.end());
        }
        count[q] = static_cast<int>(hit.size());
        if (hit.empty()) {
            mean[3 * q + 0] = mean[3 * q + 1] = mean[3 * q + 2] =
                    std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        double s[3] = {0, 0, 0};
        for (int a : hit) {
            for (int d = 0; d < 3; ++d) s[d] = s[d] + in_xyz[3 * a + d];
        }
        for (int d = 0; d < 3; ++d) {
            mean[3 * q + d] = s[d] / static_cast<double>(hit.size());
        }
    }
}

#if !defined(__clang__) && defined(__GNUC__)
#pragma GCC pop_options
#endif
#undef IMPBFF_LABELIZER_NO_FMA

// ---------------------------------------------------------------------------
// Secondary structure -- Kabsch and Sander (1983)
// ---------------------------------------------------------------------------

const double LABELIZER_DSSP_HBOND_ENERGY = -0.5;

std::string labelizer_dssp(const LabelizerStructure& s) {
    const int nr = static_cast<int>(s.residues.size());
    std::string ss(static_cast<std::size_t>(nr), '-');
    if (nr == 0) return ss;

    // Backbone, and the amide hydrogen DSSP places rather than reads.
    std::vector<LfVec> N(nr), CA(nr), C(nr), O(nr), H(nr);
    std::vector<char> ok(nr, 0), has_h(nr, 0);
    for (int i = 0; i < nr; ++i) {
        const LabelizerResidue& r = s.residues[i];
        if (r.n < 0 || r.ca < 0 || r.c < 0 || r.o < 0) continue;
        N[i] = lf_at(s.xyz, r.n);
        CA[i] = lf_at(s.xyz, r.ca);
        C[i] = lf_at(s.xyz, r.c);
        O[i] = lf_at(s.xyz, r.o);
        ok[i] = 1;
    }
    // Adjacent in the array is not adjacent in the chain. A residue the reader
    // dropped -- an unnatural amino acid, a modified residue -- and an
    // unresolved loop in a crystal structure both leave a gap in the author
    // numbering, and inferring a peptide bond across one produces a confident
    // wrong assignment rather than an error. `linked[i]` is the only thing
    // below that may assume i-1 and i are one bond apart.
    std::vector<char> linked(nr, 0);
    for (int i = 1; i < nr; ++i) {
        linked[i] = labelizer_residue_follows(s.residues[i - 1], s.residues[i]) ? 1 : 0;
    }
    // Residues i .. i+n are one unbroken stretch of chain.
    struct Run {
        const std::vector<char>& linked;
        int nr;
        bool operator()(int i, int n) const {
            if (i < 0 || i + n >= nr) return false;
            for (int k = i + 1; k <= i + n; ++k)
                if (!linked[k]) return false;
            return true;
        }
    } run = {linked, nr};

    for (int i = 1; i < nr; ++i) {
        if (!ok[i] || !ok[i - 1]) continue;
        if (!linked[i]) continue;
        if (s.residues[i].comp_id == "PRO") continue;  // no amide hydrogen
        const LfVec co = lf_unit(lf_sub(C[i - 1], O[i - 1]));
        H[i] = lf_add(N[i], co);
        has_h[i] = 1;
    }

    // hbond[i][j]: the C=O of i donates to the N-H of j.
    std::vector<std::vector<char> > hb(nr, std::vector<char>(nr, 0));
    const double q1q2f = 0.42 * 0.20 * 332.0;
    for (int i = 0; i < nr; ++i) {
        if (!ok[i]) continue;
        for (int j = 0; j < nr; ++j) {
            if (i == j || !ok[j] || !has_h[j]) continue;
            if (std::abs(i - j) < 2) continue;
            if (lf_dist(CA[i], CA[j]) > 9.0) continue;
            const double rON = lf_dist(O[i], N[j]);
            const double rCH = lf_dist(C[i], H[j]);
            const double rOH = lf_dist(O[i], H[j]);
            const double rCN = lf_dist(C[i], N[j]);
            if (rON < 1e-3 || rCH < 1e-3 || rOH < 1e-3 || rCN < 1e-3) continue;
            const double e = q1q2f * (1.0 / rON + 1.0 / rCH - 1.0 / rOH - 1.0 / rCN);
            if (e < LABELIZER_DSSP_HBOND_ENERGY) hb[i][j] = 1;
        }
    }

    // Chain-contiguous n-turns.
    std::vector<char> t3(nr, 0), t4(nr, 0), t5(nr, 0);
    for (int i = 0; i < nr; ++i) {
        for (int n = 3; n <= 5; ++n) {
            if (!run(i, n)) continue;
            const int j = i + n;
            if (!hb[i][j]) continue;
            if (n == 3) t3[i] = 1; else if (n == 4) t4[i] = 1; else t5[i] = 1;
        }
    }

    // Bridges, then ladders. A ladder of one bridge is B, longer is E.
    //
    // Ladders are joined through **beta-bulges**, which is not a refinement:
    // without it a bulged sheet fragments into isolated bridges, and on
    // maltose-binding protein that cost fourteen strand residues against the
    // reference (E -> B and E -> S). A bulge is a step of one residue on one
    // strand against up to five on the other, so two bridges of the same type
    // belong to one ladder when they advance together, one of them by exactly
    // one residue.
    struct Bridge { int i, j; bool parallel; };
    std::vector<Bridge> bridges;
    for (int i = 1; i + 1 < nr; ++i) {
        for (int j = i + 3; j + 1 < nr; ++j) {
            const bool anti = (hb[i][j] && hb[j][i]) ||
                              (hb[i - 1][j + 1] && hb[j - 1][i + 1]);
            const bool para = (hb[i - 1][j] && hb[j][i + 1]) ||
                              (hb[j - 1][i] && hb[i][j + 1]);
            if (!anti && !para) continue;
            Bridge br;
            br.i = i; br.j = j; br.parallel = para && !anti ? true : !anti ? true : false;
            br.parallel = para && !anti;
            bridges.push_back(br);
        }
    }

    // Union-find over bridges: same component means same ladder.
    std::vector<int> parent(bridges.size());
    for (std::size_t k = 0; k < parent.size(); ++k) parent[k] = static_cast<int>(k);
    struct Find {
        std::vector<int>& p;
        int operator()(int x) const {
            while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
            return x;
        }
    } find = {parent};

    for (std::size_t a = 0; a < bridges.size(); ++a) {
        for (std::size_t b = a + 1; b < bridges.size(); ++b) {
            if (bridges[a].parallel != bridges[b].parallel) continue;
            const int di = bridges[b].i - bridges[a].i;
            // Antiparallel strands run against each other, so j decreases as
            // i increases; parallel strands advance together.
            const int dj = bridges[a].parallel ? bridges[b].j - bridges[a].j
                                               : bridges[a].j - bridges[b].j;
            if (di < 1 || dj < 1 || di > 5 || dj > 5) continue;
            if (di != 1 && dj != 1) continue;   // a bulge steps 1 on one side
            const int ra = find(static_cast<int>(a)), rb = find(static_cast<int>(b));
            if (ra != rb) parent[ra] = rb;
        }
    }

    std::map<int, int> ladder_size;
    for (std::size_t k = 0; k < bridges.size(); ++k) {
        ladder_size[find(static_cast<int>(k))] += 1;
    }

    std::vector<char> in_bridge(nr, 0), in_ladder(nr, 0);
    for (std::size_t k = 0; k < bridges.size(); ++k) {
        const bool extended = ladder_size[find(static_cast<int>(k))] > 1;
        const int ends[2] = {bridges[k].i, bridges[k].j};
        for (int e = 0; e < 2; ++e) {
            in_bridge[ends[e]] = 1;
            if (extended) in_ladder[ends[e]] = 1;
        }
    }

    // Bends: the curvature of the CA trace over +/- two residues.
    std::vector<char> bend(nr, 0);
    for (int i = 2; i + 2 < nr; ++i) {
        if (!ok[i - 2] || !ok[i] || !ok[i + 2]) continue;
        if (!run(i - 2, 4)) continue;
        const LfVec a = lf_unit(lf_sub(CA[i], CA[i - 2]));
        const LfVec b = lf_unit(lf_sub(CA[i + 2], CA[i]));
        const double c = std::max(-1.0, std::min(1.0, lf_dot(a, b)));
        if (std::acos(c) * 180.0 / M_PI > 70.0) bend[i] = 1;
    }

    // Assignment, in DSSP's order of precedence: H B E G I T S.
    std::vector<char> out(nr, '-');
    // The pi-helix goes first, and that is a version difference, not a
    // preference: DSSP 2 and earlier let a 4-helix win wherever a 4-turn and
    // a 5-turn overlap, and DSSP 3.0 reversed it (Touw 2015). The reference
    // CSVs were produced against the later behaviour -- assigning H first
    // put alpha where the reference has pi on exactly one 4-residue stretch
    // of 1DDB and nowhere else -- so this reproduces what the published
    // numbers were computed with.
    // A 3-10 or pi helix is three or five residues; a shorter leftover is not
    // one. Assigning the remainder after an alpha helix has taken the rest
    // produced one- and two-residue `G` stubs at helix C-termini where the
    // reference has `T` -- six of them on maltose-binding protein.
    struct SpanFree {
        const std::vector<char>& out;
        int nr;
        bool operator()(int i, int n) const {
            if (i < 0 || i + n > nr) return false;
            for (int k = i; k < i + n; ++k)
                if (out[k] != '-') return false;
            return true;
        }
    } span_free = {out, nr};

    for (int i = 1; i < nr; ++i)
        if (t5[i - 1] && t5[i] && run(i, 4) && span_free(i, 5))
            for (int k = i; k < i + 5; ++k) out[k] = 'I';
    for (int i = 1; i < nr; ++i)
        if (t4[i - 1] && t4[i] && run(i, 3))
            for (int k = i; k < std::min(nr, i + 4); ++k)
                if (out[k] == '-') out[k] = 'H';
    for (int i = 0; i < nr; ++i)
        if (in_bridge[i] && out[i] == '-') out[i] = in_ladder[i] ? 'E' : 'B';
    for (int i = 1; i < nr; ++i)
        if (t3[i - 1] && t3[i] && run(i, 2) && span_free(i, 3))
            for (int k = i; k < i + 3; ++k) out[k] = 'G';
    for (int i = 0; i < nr; ++i) {
        if (out[i] != '-') continue;
        // A residue is in a turn when it lies strictly *between* the two
        // residues an n-turn hydrogen-bonds: DSSP marks k+1..k+n-1, not the
        // donor k or the acceptor k+n themselves. Including k marked the
        // turn's own first residue and cost nine residues of agreement
        // against the reference on 1DDB.
        bool turn = false;
        for (int n = 3; n <= 5 && !turn; ++n)
            for (int k = std::max(0, i - n + 1); k < i && !turn; ++k) {
                if (k + n <= i) continue;
                if ((n == 3 && t3[k]) || (n == 4 && t4[k]) || (n == 5 && t5[k]))
                    turn = true;
            }
        if (turn) out[i] = 'T';
    }
    for (int i = 0; i < nr; ++i)
        if (out[i] == '-' && bend[i]) out[i] = 'S';

    for (int i = 0; i < nr; ++i) ss[static_cast<std::size_t>(i)] = out[i];
    return ss;
}

// ---------------------------------------------------------------------------
// Solvent exposure
// ---------------------------------------------------------------------------

std::map<std::string, double> labelizer_max_asa(LabelizerMaxAsa scale) {
    const char* res[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU",
                           "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE",
                           "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
    // Tien 2013 theoretical; Kabsch and Sander 1983; Miller 1987.
    static const double wilke[20] = {129, 274, 195, 193, 167, 225, 223, 104,
                                     224, 197, 201, 236, 224, 240, 159, 155,
                                     172, 285, 263, 174};
    static const double sander[20] = {106, 248, 157, 163, 135, 198, 194, 84,
                                      184, 169, 164, 205, 188, 197, 136, 130,
                                      142, 227, 222, 142};
    static const double miller[20] = {113, 241, 158, 151, 140, 189, 183, 85,
                                      194, 182, 180, 211, 204, 218, 143, 122,
                                      146, 259, 229, 160};
    const double* v = scale == LABELIZER_MAXASA_SANDER ? sander
                    : scale == LABELIZER_MAXASA_MILLER ? miller : wilke;
    std::map<std::string, double> m;
    for (int i = 0; i < 20; ++i) m[res[i]] = v[i];
    return m;
}

void labelizer_residue_sasa(const LabelizerStructure& s, double probe_radius,
                     int n_sphere_points, double** out_view, int* n_out_view) {
    const std::size_t nr = s.residues.size();
    double* out = internal::new_double_view(nr, out_view, n_out_view);
    if (!out || nr == 0) return;

    std::vector<int> all(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) all[i] = static_cast<int>(i);
    const std::vector<double> pts = sphere_points(n_sphere_points);
    const std::vector<double> atom_asa =
            solvent_accessible_surface_area_per_atom(s.xyz, s.vdw, all, pts,
                                                     probe_radius);
    for (std::size_t i = 0; i < nr; ++i) {
        double total = 0.0;
        const std::vector<int>& a = s.residues[i].atoms;
        for (std::size_t k = 0; k < a.size(); ++k) total += atom_asa[a[k]];
        out[i] = total;
    }
}

void labelizer_relative_solvent_accessibility(const LabelizerStructure& s, LabelizerMaxAsa scale,
                                       double probe_radius, int n_sphere_points,
                                       double** out_view, int* n_out_view) {
    const std::size_t nr = s.residues.size();
    double* out = internal::new_double_view(nr, out_view, n_out_view);
    if (!out || nr == 0) return;

    double* area = 0;
    int n_area = 0;
    labelizer_residue_sasa(s, probe_radius, n_sphere_points, &area, &n_area);
    const std::map<std::string, double> maxasa = labelizer_max_asa(scale);
    for (std::size_t i = 0; i < nr; ++i) {
        std::map<std::string, double>::const_iterator it =
                maxasa.find(s.residues[i].comp_id);
        // A residue type the scale does not cover has no relative value.
        // Negative says "not computed"; zero would say "fully buried".
        out[i] = (it == maxasa.end() || it->second <= 0.0)
                         ? -1.0
                         : area[i] / it->second;
    }
    std::free(area);
}

namespace {

//! The solvent-excluded surface as a flat point list.
/*! Rolls the probe centre over every atom and keeps the positions no atom
    occludes, then pulls each back by one probe radius onto the contact
    surface. Shared by the two depth measures so the expensive part happens
    once per call rather than once per observable. */
std::vector<double> lf_build_surface(const LabelizerStructure& s, double probe_radius,
                                     int n_sphere_points) {
    const std::vector<double> unit = sphere_points(n_sphere_points);
    const std::size_t n_unit = unit.size() / 3;
    double r_max = 0.0;
    for (std::size_t a = 0; a < s.size(); ++a) r_max = std::max(r_max, s.vdw[a]);

    LfGrid atoms(s.xyz, r_max + probe_radius);
    std::vector<int> hit;
    std::vector<double> surface;
    surface.reserve(3 * s.size() * n_unit / 8);

    for (std::size_t a = 0; a < s.size(); ++a) {
        const LfVec c = lf_at(s.xyz, static_cast<int>(a));
        const double ra = s.vdw[a] + probe_radius;
        atoms.within(c, ra + r_max + probe_radius, hit);
        for (std::size_t j = 0; j < n_unit; ++j) {
            const LfVec dir(unit[3 * j + 0], unit[3 * j + 1], unit[3 * j + 2]);
            const LfVec p = lf_add(c, lf_scale(dir, ra));
            bool free_point = true;
            for (std::size_t k = 0; k < hit.size(); ++k) {
                const std::size_t b = static_cast<std::size_t>(hit[k]);
                if (b == a) continue;
                const double rb = s.vdw[b] + probe_radius;
                const LfVec d = lf_sub(p, lf_at(s.xyz, static_cast<int>(b)));
                if (lf_dot(d, d) < rb * rb) { free_point = false; break; }
            }
            if (!free_point) continue;
            const LfVec q = lf_add(c, lf_scale(dir, s.vdw[a]));
            surface.push_back(q.x); surface.push_back(q.y); surface.push_back(q.z);
        }
    }
    return surface;
}

}  // namespace

void labelizer_cbeta_depth(const LabelizerStructure& s, double probe_radius,
                    int n_sphere_points, double** out_view, int* n_out_view) {
    const std::size_t nr = s.residues.size();
    double* out = internal::new_double_view(nr, out_view, n_out_view);
    if (!out || nr == 0 || s.size() == 0) return;

    const std::vector<double> surface =
            lf_build_surface(s, probe_radius, n_sphere_points);
    if (surface.empty()) {
        for (std::size_t i = 0; i < nr; ++i) out[i] = 0.0;
        return;
    }
    LfGrid surf(surface, 3.0);
    for (std::size_t i = 0; i < nr; ++i) {
        LfVec cb;
        if (!lf_cbeta(s, static_cast<int>(i), cb)) { out[i] = -1.0; continue; }
        out[i] = std::sqrt(surf.nearest2(cb));
    }
}

void labelizer_residue_depth(const LabelizerStructure& s, double probe_radius,
                      int n_sphere_points, double** out_view, int* n_out_view) {
    const std::size_t nr = s.residues.size();
    double* out = internal::new_double_view(nr, out_view, n_out_view);
    if (!out || nr == 0 || s.size() == 0) return;

    const std::vector<double> surface =
            lf_build_surface(s, probe_radius, n_sphere_points);
    if (surface.empty()) {
        for (std::size_t i = 0; i < nr; ++i) out[i] = 0.0;
        return;
    }
    LfGrid surf(surface, 3.0);
    std::vector<double> atom_depth(s.size(), 0.0);
    for (std::size_t a = 0; a < s.size(); ++a) {
        atom_depth[a] = std::sqrt(surf.nearest2(lf_at(s.xyz, static_cast<int>(a))));
    }
    for (std::size_t i = 0; i < nr; ++i) {
        const std::vector<int>& a = s.residues[i].atoms;
        double total = 0.0;
        for (std::size_t k = 0; k < a.size(); ++k) total += atom_depth[a[k]];
        out[i] = a.empty() ? 0.0 : total / static_cast<double>(a.size());
    }
}

void labelizer_ses_depth(const LabelizerStructure& s, double probe_radius,
                         int n_sphere_points, bool environment, bool waters,
                         double** out_view, int* n_out_view) {
    const std::size_t nr = s.residues.size();
    const std::size_t na = s.size();
    if (!s.ses_radius.empty() && s.ses_radius.size() != na) {
        IMP_THROW("labelizer_ses_depth: " << s.ses_radius.size() << " surface radii for "
                  << na << " atoms", ValueException);
    }
    const std::size_t ne = environment ? s.environment_radius.size() : 0;
    if (environment && s.environment_xyz.size() != 3 * s.environment_radius.size()) {
        IMP_THROW("labelizer_ses_depth: " << s.environment_xyz.size() / 3
                  << " environment atoms but " << s.environment_radius.size() << " radii",
                  ValueException);
    }
    if (s.depth_xyz.size() != 3 * s.depth_residue.size()) {
        IMP_THROW("labelizer_ses_depth: " << s.depth_xyz.size() / 3 << " depth points but "
                  << s.depth_residue.size() << " residue indices", ValueException);
    }

    // The surface: the residues' atoms, then (if asked) their environment.
    std::vector<double> xyz(s.xyz.begin(), s.xyz.end());
    std::vector<double> radii;
    radii.reserve(na + ne);
    if (!s.ses_radius.empty()) {
        radii = s.ses_radius;
    } else {
        std::vector<std::string> atom_comp(na);
        for (std::size_t i = 0; i < nr; ++i) {
            const std::vector<int>& a = s.residues[i].atoms;
            for (std::size_t k = 0; k < a.size(); ++k) atom_comp[a[k]] = s.residues[i].comp_id;
        }
        for (std::size_t a = 0; a < na; ++a)
            radii.push_back(msms_atom_radius(atom_comp[a], s.atom_name[a], ""));
    }
    if (ne) {
        const bool named = s.environment_comp_id.size() == ne;
        if (!waters && !named) {
            IMP_THROW("labelizer_ses_depth: the waters cannot be left out, "
                      << s.environment_comp_id.size() << " residue names for " << ne
                      << " environment atoms", ValueException);
        }
        for (std::size_t e = 0; e < ne; ++e) {
            if (!waters && named && (labelizer_is_water(s.environment_comp_id[e]) ||
                                     labelizer_is_ion(s.environment_comp_id[e])))
                continue;
            xyz.insert(xyz.end(), s.environment_xyz.begin() + 3 * e,
                       s.environment_xyz.begin() + 3 * e + 3);
            radii.push_back(s.environment_radius[e]);
        }
    }

    // The points each residue's depth averages over.
    std::vector<double> points;
    std::vector<int> group;
    if (!s.depth_residue.empty()) {
        points = s.depth_xyz;
        group = s.depth_residue;
    } else {
        for (std::size_t i = 0; i < nr; ++i) {
            const std::vector<int>& a = s.residues[i].atoms;
            for (std::size_t k = 0; k < a.size(); ++k) {
                for (int d = 0; d < 3; ++d) points.push_back(s.xyz[3 * a[k] + d]);
                group.push_back(static_cast<int>(i));
            }
        }
    }
    for (std::size_t k = 0; k < group.size(); ++k) {
        if (group[k] >= static_cast<int>(nr)) {
            IMP_THROW("labelizer_ses_depth: depth point " << k << " names residue "
                      << group[k] << " of " << nr, ValueException);
        }
    }

    double* out = internal::new_double_view(nr, out_view, n_out_view);
    if (!out) return;
    for (std::size_t i = 0; i < nr; ++i) out[i] = std::numeric_limits<double>::quiet_NaN();
    if (nr == 0 || radii.empty() || group.empty()) return;

    const SolventExcludedSurface surface(xyz, radii, probe_radius, n_sphere_points);
    double* mean = 0;
    int n_mean = 0;
    surface.get_mean_distances(points, group, &mean, &n_mean);
    for (int i = 0; i < n_mean && i < static_cast<int>(nr); ++i) out[i] = mean[i];
    std::free(mean);
}

void labelizer_global_charge(const LabelizerStructure& s, double** out_view,
                      int* n_out_view) {
    double* out = internal::new_double_view(3, out_view, n_out_view);
    if (!out) return;
    double net = 0.0, positive = 0.0, negative = 0.0;
    for (std::size_t i = 0; i < s.residues.size(); ++i) {
        const std::string& c = s.residues[i].comp_id;
        // The `ce` term's table, so the two cannot disagree about what is
        // charged. Histidine counts as +1 here; see the header.
        double q = 0.0;
        if (c == "ARG" || c == "LYS" || c == "HIS") q = 1.0;
        else if (c == "ASP" || c == "GLU") q = -1.0;
        if (q == 0.0) continue;
        net += q;
        if (q > 0.0) positive += q; else negative += q;
    }
    out[0] = net;
    out[1] = positive;
    out[2] = negative;
}

// ---------------------------------------------------------------------------
// Conservation, imported
// ---------------------------------------------------------------------------

std::map<std::string, double> labelizer_read_consurf(const std::string& path,
                                                     bool blank_unscored) {
    std::ifstream in(path.c_str());
    if (!in) {
        IMP_THROW("labelizer_read_consurf: cannot read " << path, IOException);
    }
    std::map<std::string, double> grades;

    const bool is_pdb = path.size() > 4 &&
                        path.compare(path.size() - 4, 4, ".pdb") == 0;
    std::string line;
    if (is_pdb) {
        // The normalised grade rides in the B-factor column, and the first
        // atom of a residue carries it (conservation_score.py:107). A residue
        // is its chain, number and insertion code (column 27).
        std::set<std::string> seen;
        while (std::getline(in, line)) {
            if (line.compare(0, 4, "ATOM") != 0 || line.size() < 66) continue;
            const std::string chain = lf_strip(line.substr(21, 1));
            const int seq = std::atoi(line.substr(22, 4).c_str());
            const std::string key =
                    labelizer_residue_key(chain, seq, lf_strip(line.substr(26, 1)));
            if (!seen.insert(key).second) continue;
            const std::string b = line.substr(60, 6);
            if (blank_unscored && lf_strip(b).empty()) continue;   // not scored
            grades[key] = std::atof(b.c_str());
        }
        return grades;
    }

    // A `.grades` table: fifteen header lines, then whitespace-separated
    // columns whose third is `ALA123:A` (`THR52A:A` with an insertion code)
    // and whose fourth is the score (conservation_score.py:129).
    int skipped = 0;
    while (std::getline(in, line)) {
        if (skipped < 15) { ++skipped; continue; }
        std::istringstream ls(line);
        std::vector<std::string> f;
        std::string tok;
        while (ls >> tok) f.push_back(tok);
        if (f.size() < 4) continue;
        const std::string& pos = f[2];
        const std::size_t colon = pos.find(':');
        if (colon == std::string::npos || colon < 4) continue;
        int seq = 0;
        std::string icode;
        if (!internal::residue_number_and_insertion_code(pos.substr(3, colon - 3), &seq,
                                                         &icode))
            continue;
        grades[labelizer_residue_key(pos.substr(colon + 1), seq, icode)] =
                std::atof(f[3].c_str());
    }
    return grades;
}

IMPBFF_END_NAMESPACE
