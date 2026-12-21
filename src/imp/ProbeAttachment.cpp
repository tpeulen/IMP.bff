/**
 * \file ProbeAttachment.cpp
 * \brief Putting a probe on a residue.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */
#include <IMP/bff/imp/ProbeAttachment.h>
// atom_name, selection_from_expression
#include <IMP/bff/imp/IMPHierarchyBridge.h>

#include <IMP/bff/structure/HierarchyFrame.h>
#include <IMP/bff/internal/Text.h>
#include <IMP/bff/internal/json.h>
#include <IMP/bff/internal/PythonRandom.h>

#include <IMP/algebra/Rotation3D.h>
#include <IMP/atom/Chain.h>
#include <IMP/atom/Residue.h>
#include <IMP/atom/Selection.h>
#include <IMP/atom/hierarchy_tools.h>
#include <IMP/core/XYZ.h>
#include <IMP/bff/util/IMPCompatibility.h>
#include <IMP/rotamer/RotamerCalculator.h>
#include <IMP/rotamer/RotamerLibrary.h>

#include <algorithm>
#include <cmath>
#include <sstream>

IMPBFF_BEGIN_NAMESPACE

namespace {

//! `(chain, residue, NAME)` of an atom; an empty chain when it has none.
void atom_fields(IMP::atom::Atom atom, std::string& chain, int& residue,
                 std::string& name) {
    name = internal::trimmed(atom_name(atom));
    for (std::size_t i = 0; i < name.size(); ++i) {
        name[i] = static_cast<char>(
                std::toupper(static_cast<unsigned char>(name[i])));
    }
    chain.clear();
    residue = -1;
    // Atom is a Hierarchy: see ProbeDynamics.cpp for why no wrap.
    const IMP::atom::Hierarchy parent = atom.get_parent();
    if (parent && IMP::atom::Residue::get_is_setup(parent)) {
        residue = IMP::atom::Residue(parent).get_index();
        const IMP::atom::Hierarchy grandparent = parent.get_parent();
        if (grandparent && IMP::atom::Chain::get_is_setup(grandparent)) {
            chain = IMP::atom::Chain(grandparent).get_id();
        }
    }
}

//! The first atom of \p name in `(chain, residue)`, or null.
IMP::Particle* find_atom(IMP::atom::Hierarchy hierarchy,
                         const std::string& chain_id, int residue,
                         const std::string& insertion_code,
                         const std::string& name) {
    const std::string icode = internal::trimmed(insertion_code);
    const IMP::atom::Hierarchies atoms =
            IMP::atom::get_by_type(hierarchy, IMP::atom::ATOM_TYPE);
    for (std::size_t i = 0; i < atoms.size(); ++i) {
        std::string chain, atom_name;
        int index = -1;
        atom_fields(IMP::atom::Atom(atoms[i]), chain, index, atom_name);
        if (index != residue) continue;
        if (!chain_id.empty() && chain != chain_id) continue;
        if (atom_name != name) continue;
        if (residue_insertion_code(atoms[i].get_particle()) != icode) continue;
        return atoms[i].get_particle();
    }
    return NULL;
}

}  // namespace

IMP::algebra::Transformation3D backbone_frame(
        const IMP::algebra::Vector3D& ca, const IMP::algebra::Vector3D& n,
        const IMP::algebra::Vector3D& c) {
    // x toward N, z out of the peptide plane, y completing the set. The same
    // three cross products `backbone_rotation` publishes as a flat matrix.
    const IMP::algebra::Vector3D x = (n - ca).get_unit_vector();
    const IMP::algebra::Vector3D toward_c = (c - ca).get_unit_vector();
    const IMP::algebra::Vector3D z =
            IMP::algebra::get_vector_product(x, toward_c).get_unit_vector();
    const IMP::algebra::Vector3D y = IMP::algebra::get_vector_product(z, x);
    return IMP::algebra::Transformation3D(
            IMP::algebra::get_rotation_from_x_y_axes(x, y), ca);
}

IMP::algebra::Transformation3D backbone_frame(IMP::atom::Hierarchy hierarchy,
                                              const std::string& chain_id,
                                              int residue,
                                              const std::string& insertion_code) {
    const IMP::ParticlesTemp site = resolve_probe_site(hierarchy, chain_id,
                                                     residue, insertion_code);
    return backbone_frame(IMP::core::XYZ(site[0]).get_coordinates(),
                          IMP::core::XYZ(site[1]).get_coordinates(),
                          IMP::core::XYZ(site[2]).get_coordinates());
}

IMP::ParticlesTemp resolve_probe_site(IMP::atom::Hierarchy hierarchy,
                                    const std::string& chain_id, int residue,
                                    const std::string& insertion_code) {
    static const char* kNames[3] = {"CA", "N", "C"};
    IMP::ParticlesTemp out;
    for (int i = 0; i < 3; ++i) {
        IMP::Particle* p = find_atom(hierarchy, chain_id, residue,
                                     insertion_code, kNames[i]);
        if (p == NULL) {
            IMP_THROW("atom " << kNames[i] << " not found for chain "
                              << (chain_id.empty() ? "*" : chain_id)
                              << " residue " << residue
                              << internal::trimmed(insertion_code),
                      ValueException);
        }
        out.push_back(p);
    }
    return out;
}

IMP::ParticlesTemp select_atoms(IMP::atom::Hierarchy hierarchy,
                                const std::string& mask_text) {
    // Through IMP's own selection algebra, so what a mask names here is what
    // it names anywhere else a Selection is taken.
    IMP::atom::Selection selection =
            selection_from_expression(hierarchy, internal::trimmed(mask_text));
    const IMP::ParticleIndexes pis = selection.get_selected_particle_indexes();
    IMP::ParticlesTemp out;
    out.reserve(pis.size());
    IMP::Model* model = hierarchy.get_model();
    for (std::size_t i = 0; i < pis.size(); ++i) {
        out.push_back(model->get_particle(pis[i]));
    }
    return out;
}

std::vector<int> strip_keep_mask(const std::vector<std::string>& chains,
                                 const std::vector<int>& resseqs,
                                 const std::vector<std::string>& names,
                                 const std::string& mask_text) {
    if (chains.size() != resseqs.size() || chains.size() != names.size()) {
        IMP_THROW("strip_keep_mask: " << chains.size() << " chains, "
                                      << resseqs.size() << " residues and "
                                      << names.size() << " names",
                  ValueException);
    }
    const SelectionExpression mask = parse_strip_mask(mask_text);
    if (mask.get_needs_coordinates()) {
        IMP_THROW("strip_keep_mask: `" << mask_text << "` measures a distance,"
                  " and this table carries chains, residues and names only --"
                  " evaluate it against the structure instead",
                  ValueException);
    }
    std::vector<SelectionAtom> atoms(chains.size());
    for (std::size_t i = 0; i < chains.size(); ++i) {
        atoms[i].index = static_cast<int>(i) + 1;
        atoms[i].chain = chains[i];
        atoms[i].resi = resseqs[i];
        atoms[i].name = names[i];
    }
    const std::vector<int> selected = mask.evaluate(atoms);
    std::vector<int> keep;
    keep.reserve(chains.size());
    for (std::size_t i = 0; i < chains.size(); ++i) {
        keep.push_back(selected[i] ? 0 : 1);
    }
    return keep;
}

int strip_hierarchy(IMP::atom::Hierarchy hierarchy,
                    const std::string& mask) {
    const IMP::ParticlesTemp victims = select_atoms(hierarchy, mask);
    for (std::size_t i = 0; i < victims.size(); ++i) {
        IMP::atom::Hierarchy atom(victims[i]);
        IMP::atom::Hierarchy parent = atom.get_parent();
        if (parent) parent.remove_child(atom);
        IMP::atom::destroy(atom);
    }
    return static_cast<int>(victims.size());
}

std::vector<std::string> site_keep_atom_names() {
    // The protein backbone, which is what a labelling site keeps: the
    // selection language's own answer to `backbone`, so the two cannot drift
    // apart. **CB is not in it** -- that is what separates this keep-set from
    // the AV default (#IMP::bff::backbone_atom_names plus the attachment
    // atom), and the difference is the point, not an oversight.
    return protein_backbone_atom_names();
}

int strip_sidechain_at_site(IMP::atom::Hierarchy hierarchy,
                            const std::string& chain_id, int residue,
                            const std::vector<std::string>& keep_atom_names,
                            const std::string& insertion_code) {
    const std::vector<std::string> keep =
            keep_atom_names.empty() ? site_keep_atom_names() : keep_atom_names;
    return strip_hierarchy(hierarchy,
                           site_strip_mask(chain_id, residue, keep,
                                           internal::trimmed(insertion_code)));
}

void place_probe(IMP::atom::Hierarchy probe,
                 const IMP::algebra::Transformation3D& frame) {
    IMP::atom::transform(probe, frame);
}

void place_probe_from_coords(IMP::atom::Hierarchy probe,
                             const IMP::algebra::Vector3D& ca,
                             const IMP::algebra::Vector3D& n,
                             const IMP::algebra::Vector3D& c) {
    place_probe(probe, backbone_frame(ca, n, c));
}

void align_hierarchies(IMP::atom::Hierarchy source, const std::string& chain_id,
                       int residue, const IMP::algebra::Vector3D& ca,
                       const IMP::algebra::Vector3D& n,
                       const IMP::algebra::Vector3D& c,
                       const std::string& insertion_code) {
    // Out of the source residue's frame and into the target's; what is left
    // is the move that takes one onto the other.
    const IMP::algebra::Transformation3D from =
            backbone_frame(source, chain_id, residue, insertion_code);
    const IMP::algebra::Transformation3D to = backbone_frame(ca, n, c);
    IMP::atom::transform(source, to * from.get_inverse());
}

std::vector<ProbeAttachment> attach_probes(
        IMP::atom::Hierarchy protein,
        const std::vector<ProbeAttachment>& attachments,
        bool strip_site_sidechain) {
    std::vector<ProbeAttachment> out = attachments;
    for (std::size_t i = 0; i < out.size(); ++i) {
        // The frame is read before anything is stripped. The side chain goes
        // and the backbone that defines the frame stays, so it would not
        // matter -- reading first is what keeps that an invariant rather than
        // an assumption about which atoms a mask happens to name.
        out[i].set_frame(backbone_frame(protein, out[i].get_chain(),
                                        out[i].get_residue(),
                                        out[i].get_insertion_code()));
        if (strip_site_sidechain) {
            out[i].set_n_stripped(strip_sidechain_at_site(
                    protein, out[i].get_chain(), out[i].get_residue(),
                    std::vector<std::string>(), out[i].get_insertion_code()));
        }
        place_probe(out[i].get_probe(), out[i].get_frame());
    }
    return out;
}

std::vector<std::string> fluorophore_types() {
    std::vector<std::string> out;
    out.push_back("donor");
    out.push_back("acceptor");
    out.push_back("unspecified");
    return out;
}

std::string probe_position_flrcif_items() {
    nlohmann::json out;
    out["asym_id"] = "_flr_poly_probe_position.asym_id";
    out["seq_id"] = "_flr_poly_probe_position.seq_id";
    // an mmfdb extension of the category (mmfdb_flr_ext.dic 1.18): flrCIF's
    // seq_id is a label_seq_id and has no insertion code; the fps dialect's
    // residue number is the author's, which does
    out["insertion_code"] = "_flr_poly_probe_position.pdbx_PDB_ins_code";
    out["comp_id"] = "_flr_poly_probe_position.comp_id";
    out["atom_id"] = "_flr_poly_probe_position.atom_id";
    out["auth_name"] = "_flr_poly_probe_position.auth_name";
    out["mutation_flag"] = "_flr_poly_probe_position.mutation_flag";
    out["modification_flag"] = "_flr_poly_probe_position.modification_flag";
    out["fluorophore_type"] = "_flr_sample_probe_details.fluorophore_type";
    out["description"] = "_flr_sample_probe_details.description";
    out["dye"] = "_flr_sample_probe_details.probe_id";
    return out.dump();
}

std::string quencher_flrcif_items() {
    nlohmann::json out;
    out["comp_id"] = "_flr_poly_probe_position.comp_id";
    out["asym_id"] = "_flr_poly_probe_position.asym_id";
    out["seq_id"] = "_flr_poly_probe_position.seq_id";
    out["insertion_code"] = "_flr_poly_probe_position.pdbx_PDB_ins_code";
    out["atom_ids"] = "_flr_poly_probe_position.atom_id";
    // bff-native: no quenching category anywhere in the stack's dictionaries.
    out["rate_constant"] = nullptr;
    out["attenuation_length"] = nullptr;
    out["contact_distance"] = nullptr;
    out["dye"] = nullptr;
    return out.dump();
}

ProbePosition::ProbePosition(const std::string& asym_id, int seq_id, const std::string& atom_id,
             const std::string& probe, const std::string& fluorophore_type,
             const std::string& insertion_code)
    : asym_id(asym_id), seq_id(seq_id),
      insertion_code(internal::trimmed(insertion_code)), atom_id(atom_id), probe(probe),
      fluorophore_type(fluorophore_type), mutation_flag(false),
      modification_flag(false) {
    const std::vector<std::string> roles = fluorophore_types();
    if (std::find(roles.begin(), roles.end(), fluorophore_type) ==
        roles.end()) {
        IMP_THROW("fluorophore_type must be donor, acceptor or unspecified, "
                  "not '" << fluorophore_type << "'",
                  ValueException);
    }
}

void ProbePosition::set_probe(const Probe& d) {
    dye = d;
    probe = d.name;
}

std::string ProbePosition::get_key() const {
    std::ostringstream out;
    out << asym_id << ":" << seq_id << insertion_code << ":" << atom_id;
    return out.str();
}

std::string ProbePosition::get_source_info() const {
    nlohmann::json out;
    out["chain_identifier"] = asym_id;
    out["residue_seq_number"] = seq_id;
    // only where there is one, so a position without one writes what it did
    if (!insertion_code.empty()) out["insertion_code"] = insertion_code;
    out["atom_name"] = atom_id;
    return out.dump();
}

bool ProbePosition::operator==(const ProbePosition& other) const {
    return asym_id == other.asym_id && seq_id == other.seq_id &&
           insertion_code == other.insertion_code &&
           atom_id == other.atom_id && probe == other.probe &&
           fluorophore_type == other.fluorophore_type;
}

ProbePosition probe_position_from_source_info(const std::string& source_info_json,
                             const Probe& dye) {
    nlohmann::json info = nlohmann::json::parse(source_info_json, NULL, false);
    if (info.is_discarded() || !info.is_object()) info = nlohmann::json::object();
    ProbePosition out;
    out.asym_id = info.value("chain_identifier", std::string());
    out.seq_id = info.value("residue_seq_number", 0);
    out.insertion_code = internal::trimmed(info.value("insertion_code", std::string()));
    out.atom_id = info.value("atom_name", std::string("CB"));
    out.set_probe(dye);
    return out;
}

namespace {

//! The residue decorator at (chain, resnum), or an unset one.
IMP::atom::Residue residue_at(IMP::atom::Hierarchy hierarchy,
                              const std::string& chain_id, int resnum,
                              const std::string& insertion_code) {
    IMP::atom::Selection sel(hierarchy);
    sel.set_chain_id(chain_id);
    sel.set_residue_index(resnum);
    sel.set_resolution(IMP::atom::ALL_RESOLUTIONS);
    // a residue index selects 52, 52A and 52B alike
    const IMP::ParticlesTemp selected =
            select_insertion_code(sel.get_selected_particles(), insertion_code);
    for (unsigned int i = 0; i < selected.size(); ++i) {
        if (IMP::atom::Residue::get_is_setup(selected[i])) {
            return IMP::atom::Residue(selected[i]);
        }
    }
    // A selection resolves to atoms when the hierarchy has no residue-level
    // representation to select; the residue is then the atom's parent.
    for (unsigned int i = 0; i < selected.size(); ++i) {
        IMP::atom::Hierarchy parent =
                IMP::atom::Hierarchy(selected[i]).get_parent();
        if (parent && IMP::atom::Residue::get_is_setup(parent)) {
            return IMP::atom::Residue(parent);
        }
    }
    return IMP::atom::Residue();
}

}  // namespace

IMP::algebra::Vector3D get_anchor_cb_position(IMP::atom::Hierarchy hierarchy,
                                              std::string chain_id, int resnum,
                                              std::string rl_path,
                                              double prob_threshold,
                                              std::string insertion_code) {
    insertion_code = internal::trimmed(insertion_code);
    IMP::atom::Residue residue =
            residue_at(hierarchy, chain_id, resnum, insertion_code);
    IMP_USAGE_CHECK(residue, "no residue " << chain_id << resnum
                                           << insertion_code
                                           << " in the structure");

    IMP_NEW(IMP::rotamer::RotamerLibrary, library, ());
    if (!rl_path.empty()) library->read_library_file(rl_path);
    IMP_NEW(IMP::rotamer::RotamerCalculator, calculator, (library));
    const IMP::rotamer::ResidueRotamer rotamer =
            calculator->get_rotamer(residue, prob_threshold);

    // Index 0 is the deposited geometry and index 1 the best rotamer, so a
    // size of one means the library had nothing to say about this residue --
    // glycine, or a residue it does not carry.
    if (rotamer.get_size() > 1 &&
        rotamer.get_atom_exists(IMP::atom::AT_CB)) {
        return rotamer.get_coordinates(1, IMP::atom::AT_CB);
    }

    const IMP::ParticlesTemp cb = select_atoms(
            hierarchy, "chain " + chain_id + " and resid " +
                               std::to_string(resnum) + insertion_code +
                               " and name CB");
    IMP_USAGE_CHECK(!cb.empty(), "residue " << chain_id << resnum
                                            << insertion_code
                                            << " has no C-beta, in the "
                                            << "library or in the structure");
    return IMP::core::XYZ(cb[0]).get_coordinates();
}

ProbeCollisionWalk probe_collision_walk(
        IMP::atom::Hierarchy protein, IMP::atom::Hierarchy probe,
        const LinkerGeometry& geometry, const std::string& chain, int residue,
        int n_steps, int seed, int save_every, double interaction_sphere,
        double proposal_sigma, double obstacle_radius, double contact_margin,
        const std::string& insertion_code) {
    const IMP::ParticlesTemp site =
            resolve_probe_site(protein, chain, residue, insertion_code);
    const IMP::algebra::Vector3D ca = IMP::core::XYZ(site[0]).get_coordinates();
    const IMP::algebra::Vector3D n = IMP::core::XYZ(site[1]).get_coordinates();
    const IMP::algebra::Vector3D c = IMP::core::XYZ(site[2]).get_coordinates();

    // Obstacles: protein atoms near the site, the site's own residue and its
    // two backbone neighbours left out (they are bonded to the probe).
    std::vector<double> obstacle_xyz;
    const IMP::atom::Hierarchies atoms =
            IMP::atom::get_by_type(protein, IMP::atom::ATOM_TYPE);
    for (std::size_t i = 0; i < atoms.size(); ++i) {
        IMP::atom::Hierarchy res_p = atoms[i].get_parent();
        if (!res_p || !IMP::atom::Residue::get_is_setup(res_p)) continue;
        IMP::atom::Hierarchy chain_p = res_p.get_parent();
        if (!chain_p || !IMP::atom::Chain::get_is_setup(chain_p)) continue;
        const std::string cid = IMP::atom::Chain(chain_p).get_id();
        const int ridx = IMP::atom::Residue(res_p).get_index();
        if (cid == chain && ridx >= residue - 1 && ridx <= residue + 1) continue;
        const IMP::algebra::Vector3D v = IMP::core::XYZ(atoms[i]).get_coordinates();
        const double dx = v[0] - ca[0], dy = v[1] - ca[1], dz = v[2] - ca[2];
        if (std::sqrt(dx * dx + dy * dy + dz * dz) <= interaction_sphere) {
            obstacle_xyz.push_back(v[0]);
            obstacle_xyz.push_back(v[1]);
            obstacle_xyz.push_back(v[2]);
        }
    }
    const double contact = obstacle_radius + contact_margin;
    const std::size_t n_obstacles = obstacle_xyz.size() / 3;

    const IMP::atom::Hierarchies tested =
            IMP::atom::get_by_type(probe, IMP::atom::ATOM_TYPE);
    const IMP::atom::Hierarchies leaves = IMP::atom::get_leaves(probe);

    const auto n_collisions = [&]() {
        if (n_obstacles == 0) return 0;
        int count = 0;
        for (std::size_t i = 0; i < tested.size(); ++i) {
            const IMP::algebra::Vector3D v =
                    IMP::core::XYZ(tested[i]).get_coordinates();
            for (std::size_t k = 0; k < n_obstacles; ++k) {
                const double dx = v[0] - obstacle_xyz[3 * k];
                const double dy = v[1] - obstacle_xyz[3 * k + 1];
                const double dz = v[2] - obstacle_xyz[3 * k + 2];
                if (std::sqrt(dx * dx + dy * dy + dz * dz) < contact) {
                    ++count;
                    break;
                }
            }
        }
        return count;
    };
    // `apply` turns the reference geometry, so the probe is rebuilt from it
    // every step rather than drifting through repeated rotations.
    const auto set_config = [&](const std::vector<double>& config) {
        apply_coordinates(probe, geometry.apply(config));
        place_probe_from_coords(probe, ca, n, c);
    };

    ProbeCollisionWalk out;
    out.n_steps = n_steps;
    out.n_atoms = static_cast<int>(leaves.size());
    const std::size_t n_dof = static_cast<std::size_t>(
            geometry.get_number_of_torsions() + geometry.get_number_of_angles());
    std::vector<double> current(n_dof, 0.0);
    internal::PythonRandom rng(seed);

    set_config(current);
    int current_clashes = n_collisions();
    for (int step = 0; step < n_steps; ++step) {
        std::vector<double> proposal(n_dof);
        for (std::size_t k = 0; k < n_dof; ++k) {
            proposal[k] = current[k] + rng.gauss(0.0, proposal_sigma);
        }
        set_config(proposal);
        const int clashes = n_collisions();
        if (clashes <= current_clashes) {
            current.swap(proposal);
            current_clashes = clashes;
            ++out.n_accepted;
        } else {
            set_config(current);
        }
        if (save_every > 0 && (step + 1) % save_every == 0) {
            for (std::size_t i = 0; i < leaves.size(); ++i) {
                const IMP::algebra::Vector3D v =
                        IMP::core::XYZ(leaves[i]).get_coordinates();
                out.frames.push_back(v[0]);
                out.frames.push_back(v[1]);
                out.frames.push_back(v[2]);
            }
            ++out.n_frames;
        }
    }
    out.n_clashing = current_clashes;
    return out;
}

IMPBFF_END_NAMESPACE
