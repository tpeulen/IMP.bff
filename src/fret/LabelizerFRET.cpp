/**
 * \file LabelizerFRET.cpp
 * \brief The Labelizer FRET pair score: which two labelling sites make the
 *        most informative FRET assay.
 *
 * Copyright 2007-2026 IMP Inventors. All rights reserved.
 */

#include <IMP/bff/fret/LabelizerFRET.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <set>
#include <IMP/bff/probe/ProbeAccessibleVolumeBuilder.h>
#include <IMP/bff/probe/ProbeAccessibleVolume.h>
#include <IMP/bff/structure/VdwRadii.h>
#include <IMP/bff/internal/OutputView.h>

#include <limits>

IMPBFF_BEGIN_NAMESPACE

namespace {

//! The van der Waals radius the reference gives every atom (`config.py`).
const double LF_COLLISION_RADIUS = 1.7;

struct LfPoint {
    double x, y, z;
    LfPoint() : x(0), y(0), z(0) {}
    LfPoint(double a, double b, double c) : x(a), y(b), z(c) {}
};

double lf_distance(const LfPoint& a, const LfPoint& b) {
    const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

//! A dye at a site: its mean position, and its cloud when it has one.
/*! The cloud is kept, not reduced to its mean, because the pair distance the
    reference reports is a property of the two *distributions* -- see
    #IMP::bff::LabelizerFRETOptions::distance_type. */
struct LfSite {
    int residue;
    std::string key;
    LfPoint mean;
    bool placed;
    //! `States` rather than `ProbeAccessibleVolume`: the pair distance needs only
    //! the cloud, and the density grid an AV also carries is a large thing to
    //! copy per site.
    States av;
    bool has_av;
    LfSite() : residue(-1), placed(false), has_av(false) {}
};

//! The distance between two placed dyes.
/*! Two clouds give the distance the options ask for; two points can only give
    the distance between them, which is what the reference's point models do.
    A volume site without a cloud is never placed (lf_place_sites), so a
    volume distance is never measured between attachment points. */
double lf_pair_distance(const LfSite& a, const LfSite& b,
                        const LabelizerFRETOptions& options) {
    if (a.has_av && b.has_av) {
        return model_distance(a.av, b.av, options.distance_type,
                              options.forster_radius);
    }
    return lf_distance(a.mean, b.mean);
}

}  // namespace

// ---------------------------------------------------------------------------
// The scores
// ---------------------------------------------------------------------------

double labelizer_joined_label_score(const std::vector<double>& scores, LabelizerModel model) {
    if (scores.empty()) return 0.0;
    double prod = 1.0;
    for (std::size_t i = 0; i < scores.size(); ++i) prod *= scores[i];
    if (prod < 0.0) return 0.0;
    // The published exponent is a flat 0.5 whatever the count
    // (fret_score.py:220); the geometric mean is the commented-out line below
    // it. They agree for two scores and not for four.
    const double exponent = (model == LABELIZER_MODEL_PUBLISHED)
                                    ? 0.5
                                    : 1.0 / static_cast<double>(scores.size());
    return std::pow(prod, exponent);
}

double labelizer_pair_score_single(double joined_label_score, double distance,
                            double forster_radius) {
    const double e = fret_efficiency(distance, forster_radius);
    return joined_label_score * (1.0 - 2.0 * std::fabs(e - 0.5));
}

double labelizer_pair_score_double(double joined_label_score, double distance_1,
                            double distance_2, double forster_radius) {
    const double e1 = fret_efficiency(distance_1, forster_radius);
    const double e2 = fret_efficiency(distance_2, forster_radius);
    return joined_label_score * std::fabs(e1 - e2);
}

double labelizer_pair_score_negative_control(double joined_label_score,
                                      double distance_1, double distance_2,
                                      double forster_radius) {
    const double e1 = fret_efficiency(distance_1, forster_radius);
    const double e2 = fret_efficiency(distance_2, forster_radius);
    const double mid = 1.0 - std::fabs(1.0 - (e1 + e2));
    const double flat = std::max(0.0, 1.0 - 20.0 * std::fabs(e1 - e2));
    return joined_label_score * mid * flat;
}

// ---------------------------------------------------------------------------
// Where the dye is
// ---------------------------------------------------------------------------

void labelizer_alpha_cone_mean_position(const LabelizerStructure& s, int residue,
                                 const LabelizerFRETOptions& options,
                                 double** out_view, int* n_out_view) {
    double* cb = 0;
    int n_cb = 0;
    labelizer_cbeta_position(s, residue, &cb, &n_cb);
    if (n_cb != 3) {
        std::free(cb);
        internal::new_double_view(0, out_view, n_out_view);
        return;
    }
    const LfPoint c(cb[0], cb[1], cb[2]);
    std::free(cb);

    // The centroid of everything within the cone radius of the attachment.
    double sx = 0, sy = 0, sz = 0;
    std::size_t n = 0;
    const double r2 = options.alpha_cone_radius * options.alpha_cone_radius;
    for (std::size_t a = 0; a < s.size(); ++a) {
        const double dx = s.xyz[3 * a + 0] - c.x;
        const double dy = s.xyz[3 * a + 1] - c.y;
        const double dz = s.xyz[3 * a + 2] - c.z;
        if (dx * dx + dy * dy + dz * dz > r2) continue;
        sx += s.xyz[3 * a + 0]; sy += s.xyz[3 * a + 1]; sz += s.xyz[3 * a + 2];
        ++n;
    }
    if (options.alpha_cone_environment) {
        // the environment, its waters left out
        const std::size_t ne = s.environment_xyz.size() / 3;
        const bool named = s.environment_comp_id.size() == ne;
        for (std::size_t e = 0; e < ne; ++e) {
            if (named && (labelizer_is_water(s.environment_comp_id[e]) ||
                          labelizer_is_ion(s.environment_comp_id[e])))
                continue;
            const double* p = &s.environment_xyz[3 * e];
            const double dx = p[0] - c.x, dy = p[1] - c.y, dz = p[2] - c.z;
            if (dx * dx + dy * dy + dz * dz > r2) continue;
            sx += p[0]; sy += p[1]; sz += p[2];
            ++n;
        }
    }
    if (n == 0) {
        internal::new_double_view(0, out_view, n_out_view);
        return;
    }
    const LfPoint centroid(sx / n, sy / n, sz / n);
    const double d = lf_distance(c, centroid);
    if (d < 1e-9) {
        internal::new_double_view(0, out_view, n_out_view);
        return;
    }

    double off = options.alpha_cone_offset;
    if (off < 0.0) {
        // b + 0.54*ll - 0.0225*ll^2 (fret_score.py:344): an empirical fit of
        // how far the linker reaches, not a derived quantity.
        const double r_min = std::min(options.r1, std::min(options.r2, options.r3));
        const double b = std::max(LF_COLLISION_RADIUS,
                                  2.0 * r_min - LF_COLLISION_RADIUS);
        const double ll = options.linker_length;
        off = b + 0.54 * ll - 0.0225 * ll * ll;
    }
    const double reach = (0.75 - d / options.alpha_cone_radius) *
                         (options.linker_length + off);
    const LfPoint dir((c.x - centroid.x) / d, (c.y - centroid.y) / d,
                      (c.z - centroid.z) / d);

    double* b = internal::new_double_view(3, out_view, n_out_view);
    if (b) {
        b[0] = c.x + reach * dir.x;
        b[1] = c.y + reach * dir.y;
        b[2] = c.z + reach * dir.z;
    }
}

// -------- the accessible volume of a site --------

ProbeAccessibleVolume labelizer_site_av(const std::string& pdb_path,
                                       const std::string& chain, int seq_id,
                                       const LabelizerFRETOptions& options,
                                       const std::string& insertion_code) {
    std::vector<PDBAtomRecord> kept = labelling_site_obstacles(
            read_pdb_records(pdb_path), chain, seq_id, insertion_code);
    if (!options.obstacle_ions) {
        std::vector<PDBAtomRecord> no_ions;
        no_ions.reserve(kept.size());
        for (const PDBAtomRecord& r : kept)
            if (!(r.hetatm && labelizer_is_ion(r.res_name))) no_ions.push_back(r);
        kept.swap(no_ions);
    }
    // The attachment point: the Cbeta; for a glycine, or a residue whose Cbeta
    // is missing, the ideal one built from N, CA and C
    // (#labelizer_cbeta_position) -- never the C-alpha, which puts the dye
    // 1.5 A deeper into the protein.
    LabelizerStructure site;
    site.residues.resize(1);
    LabelizerResidue& residue = site.residues[0];
    std::vector<double> xyzr;
    xyzr.reserve(4 * kept.size());
    for (const PDBAtomRecord& r : kept) {
        xyzr.push_back(r.x);
        xyzr.push_back(r.y);
        xyzr.push_back(r.z);
        xyzr.push_back(imp_atom_radius(r.res_name, r.atom_name) * options.radius_scale);
        if (r.resseq != seq_id || r.insertion_code != insertion_code ||
            (!chain.empty() && r.chain != chain) || r.hetatm)
            continue;
        int* slot = r.atom_name == "N" ? &residue.n
                  : r.atom_name == "CA" ? &residue.ca
                  : r.atom_name == "C" ? &residue.c
                  : (r.atom_name == "CB" && r.res_name != "GLY") ? &residue.cb : 0;
        if (!slot || *slot >= 0) continue;
        *slot = static_cast<int>(site.vdw.size());
        site.xyz.push_back(r.x);
        site.xyz.push_back(r.y);
        site.xyz.push_back(r.z);
        site.vdw.push_back(0.0);
    }
    double* cb = 0;
    int n_cb = 0;
    labelizer_cbeta_position(site, 0, &cb, &n_cb);
    if (n_cb != 3) {
        std::free(cb);
        IMP_THROW("no Cbeta, and no N, CA and C to build one, for " << chain << seq_id
                  << insertion_code << " in " << pdb_path, ValueException);
    }
    const std::vector<double> source(cb, cb + 3);
    std::free(cb);
    return get_av(xyzr.data(), static_cast<int>(kept.size()), 4, source,
                  options.linker_length, options.linker_width, options.r1, options.r2,
                  options.r3, options.grid_resolution, options.allowed_sphere_radius, 0,
                  options.lattice_on_source);
}

void labelizer_probe_mean_position(const LabelizerStructure& s, const std::string& pdb_path,
                          int residue, const LabelizerFRETOptions& options,
                          double** out_view, int* n_out_view) {
    if (residue < 0 || residue >= static_cast<int>(s.residues.size())) {
        internal::new_double_view(0, out_view, n_out_view);
        return;
    }
    if (options.probe_model == PROBE_MODEL_CBETA) {
        labelizer_cbeta_position(s, residue, out_view, n_out_view);
        return;
    }
    if (options.probe_model == PROBE_MODEL_ALPHA_CONE) {
        labelizer_alpha_cone_mean_position(s, residue, options, out_view, n_out_view);
        return;
    }

    // The real cloud, through the module's own builder. A site whose volume
    // comes back empty is a site no dye fits at -- the reference calls that
    // "fewer than a thousand grid points" and skips it (fret_score.py:708);
    // here an empty cloud says the same thing without a magic count.
    const LabelizerResidue& r = s.residues[residue];
    ProbeAccessibleVolume av =
            labelizer_site_av(pdb_path, r.chain, r.seq_id, options, r.insertion_code);
    double* mp = 0;
    int n_mp = 0;
    av.get_mean_position(&mp, &n_mp);
    if (n_mp != 3) {
        std::free(mp);
        internal::new_double_view(0, out_view, n_out_view);
        return;
    }
    double* b = internal::new_double_view(3, out_view, n_out_view);
    if (b) { b[0] = mp[0]; b[1] = mp[1]; b[2] = mp[2]; }
    std::free(mp);
}

// ---------------------------------------------------------------------------
// The pairs
// ---------------------------------------------------------------------------

namespace {

//! Every site above the label-score threshold, with its dye position placed.
/*! The placement happens once per site. The reference places the inner site
    again for every outer site, which is where its exact mode spends its time. */
std::vector<LfSite> lf_place_sites(
        const LabelizerStructure& s, const std::string& pdb_path,
        const std::map<std::string, double>& label_scores,
        const LabelizerFRETOptions& options, ProbeModel probe_model) {
    LabelizerFRETOptions o = options;
    o.probe_model = probe_model;
    std::vector<LfSite> out;
    for (std::size_t i = 0; i < s.residues.size(); ++i) {
        const LabelizerResidue& r = s.residues[i];
        const std::string key = labelizer_residue_key(r.chain, r.seq_id, r.insertion_code);
        std::map<std::string, double>::const_iterator it = label_scores.find(key);
        if (it == label_scores.end()) continue;
        if (it->second < options.label_score_threshold) continue;

        LfSite site;
        site.residue = static_cast<int>(i);
        site.key = key;

        if (probe_model == PROBE_MODEL_ACCESSIBLE_VOLUME) {
            // Keep the cloud: the pair distance is a property of the two
            // distributions, not of their two mean positions. A site whose
            // volume is empty -- no dye fits there -- or that has no
            // attachment point is not placed, so it pairs with nothing.
            ProbeAccessibleVolume built;
            try {
                built = labelizer_site_av(pdb_path, r.chain, r.seq_id, options,
                                          r.insertion_code);
            } catch (const IMP::ValueException&) {
                continue;
            }
            if (built.get_n_points() == 0) continue;

            double* pts = 0; int n_pts = 0;
            built.get_points(&pts, &n_pts);
            std::vector<double> cloud(pts, pts + std::max(0, n_pts));
            std::free(pts);
            double* ap = 0; int n_ap = 0;
            built.get_attachment_point(&ap, &n_ap);
            const std::vector<double> anchor(ap, ap + std::max(0, n_ap));
            std::free(ap);

            site.av = States(cloud, anchor);
            double* mp = 0;
            int n_mp = 0;
            site.av.get_mean_position(&mp, &n_mp);
            if (n_mp == 3 && site.av.get_n_points() > 0) {
                site.mean = LfPoint(mp[0], mp[1], mp[2]);
                site.placed = true;
                site.has_av = true;
            }
            std::free(mp);
        } else {
            double* p = 0;
            int n = 0;
            labelizer_probe_mean_position(s, pdb_path, static_cast<int>(i), o, &p, &n);
            if (n == 3) {
                site.mean = LfPoint(p[0], p[1], p[2]);
                site.placed = true;
            }
            std::free(p);
        }
        if (site.placed) out.push_back(site);
    }
    return out;
}

bool lf_by_score(const LabelizerFRETPairScore& a, const LabelizerFRETPairScore& b) {
    return a.value > b.value;
}

//! Does this ordered pair of chains match the requested donor/acceptor pair?
/*! With neither chain set every pair is kept, which is what this module did
    before the fields existed. */
bool lf_chains_wanted(const LabelizerFRETOptions& options, const std::string& first,
                      const std::string& second) {
    if (options.donor_chain.empty() && options.acceptor_chain.empty())
        return true;
    if (!options.donor_chain.empty() && first != options.donor_chain)
        return false;
    if (!options.acceptor_chain.empty() && second != options.acceptor_chain)
        return false;
    return true;
}

//! The chain of \p state_1 that carries the same site in state 2.
std::string lf_mapped_chain(const LabelizerFRETOptions& options,
                            const std::string& chain) {
    std::map<std::string, std::string>::const_iterator it =
            options.chain_map.find(chain);
    return it == options.chain_map.end() ? chain : it->second;
}

//! Does the screen have a refinement stage at all?
bool lf_refines(const LabelizerFRETOptions& options) {
    return options.n_refine > 0 && options.refine_probe_model != options.probe_model;
}

//! The options a refined row is measured with.
LabelizerFRETOptions lf_refine_options(const LabelizerFRETOptions& options) {
    LabelizerFRETOptions o = options;
    o.probe_model = options.refine_probe_model;
    return o;
}

//! The sites named in \p wanted, placed with the refinement's model, by key.
std::map<std::string, LfSite> lf_refined_sites(
        const LabelizerStructure& s, const std::string& pdb_path,
        const std::map<std::string, double>& label_scores,
        const std::set<std::string>& wanted, const LabelizerFRETOptions& options) {
    std::map<std::string, double> subset;
    for (std::set<std::string>::const_iterator it = wanted.begin(); it != wanted.end();
         ++it) {
        std::map<std::string, double>::const_iterator ls = label_scores.find(*it);
        if (ls != label_scores.end()) subset[*it] = ls->second;
    }
    const std::vector<LfSite> placed =
            lf_place_sites(s, pdb_path, subset, options, options.refine_probe_model);
    std::map<std::string, LfSite> out;
    for (std::size_t k = 0; k < placed.size(); ++k) out[placed[k].key] = placed[k];
    return out;
}

//! Remove the rows marked in \p drop.
/*! A top pair whose refined site has no accessible volume is a pair no dye
    fits at. It is removed rather than kept at its screened distance or
    measured between the attachment points: either would rank it next to
    pairs whose distance came from two clouds. */
void lf_erase(std::vector<LabelizerFRETPairScore>* rows, const std::vector<bool>& drop) {
    std::size_t w = 0;
    for (std::size_t k = 0; k < rows->size(); ++k)
        if (!drop[k]) (*rows)[w++] = (*rows)[k];
    rows->resize(w);
}

//! The refined site of a chain and residue, or null when it was not placed.
const LfSite* lf_find(const std::map<std::string, LfSite>& sites,
                      const std::string& chain, int seq_id,
                      const std::string& insertion_code) {
    std::map<std::string, LfSite>::const_iterator it =
            sites.find(labelizer_residue_key(chain, seq_id, insertion_code));
    return it == sites.end() ? 0 : &it->second;
}

}  // namespace

std::vector<LabelizerFRETPairScore> labelizer_fret_pair_scores(
        const std::string& pdb_path,
        const std::map<std::string, double>& label_scores,
        const LabelizerFRETOptions& options) {
    const LabelizerStructure s = labelizer_read_structure(pdb_path);
    const std::vector<LfSite> sites =
            lf_place_sites(s, pdb_path, label_scores, options, options.probe_model);

    std::vector<LabelizerFRETPairScore> out;
    for (std::size_t i = 0; i < sites.size(); ++i) {
        for (std::size_t j = i + 1; j < sites.size(); ++j) {
            const LabelizerResidue& ri = s.residues[sites[i].residue];
            const LabelizerResidue& rj = s.residues[sites[j].residue];
            // Only i<j is enumerated, so a donor/acceptor chain pair has to be
            // accepted in either order -- (A5, B7) and (B5, A7) are both
            // "donor in A, acceptor in B" labellings of distinct site pairs.
            if (!lf_chains_wanted(options, ri.chain, rj.chain) &&
                !lf_chains_wanted(options, rj.chain, ri.chain))
                continue;
            std::vector<double> ls;
            ls.push_back(label_scores.find(sites[i].key)->second);
            ls.push_back(label_scores.find(sites[j].key)->second);

            LabelizerFRETPairScore p;
            p.asym_id_1 = ri.chain; p.seq_id_1 = ri.seq_id;
            p.insertion_code_1 = ri.insertion_code;
            p.asym_id_2 = rj.chain; p.seq_id_2 = rj.seq_id;
            p.insertion_code_2 = rj.insertion_code;
            p.joined_label_score = labelizer_joined_label_score(ls, options.model);
            p.distance = lf_pair_distance(sites[i], sites[j], options);
            p.distance_2 = std::numeric_limits<double>::quiet_NaN();
            p.probe_model = options.probe_model;
            p.value = labelizer_pair_score_single(p.joined_label_score, p.distance,
                                           options.forster_radius);
            out.push_back(p);
        }
    }
    std::sort(out.begin(), out.end(), lf_by_score);

    // Refine the best few with the expensive dye model. Only the sites those
    // pairs actually use are rebuilt.
    if (lf_refines(options)) {
        const std::size_t n =
                std::min(static_cast<std::size_t>(options.n_refine), out.size());
        std::set<std::string> wanted;
        for (std::size_t k = 0; k < n; ++k) {
            wanted.insert(labelizer_residue_key(out[k].asym_id_1, out[k].seq_id_1,
                                                out[k].insertion_code_1));
            wanted.insert(labelizer_residue_key(out[k].asym_id_2, out[k].seq_id_2,
                                                out[k].insertion_code_2));
        }
        const std::map<std::string, LfSite> refined =
                lf_refined_sites(s, pdb_path, label_scores, wanted, options);
        const LabelizerFRETOptions refine_options = lf_refine_options(options);
        std::vector<bool> drop(out.size(), false);
        for (std::size_t k = 0; k < n; ++k) {
            const LfSite* a = lf_find(refined, out[k].asym_id_1, out[k].seq_id_1,
                                      out[k].insertion_code_1);
            const LfSite* b = lf_find(refined, out[k].asym_id_2, out[k].seq_id_2,
                                      out[k].insertion_code_2);
            if (!a || !b) {
                drop[k] = true;
                continue;
            }
            out[k].distance = lf_pair_distance(*a, *b, refine_options);
            out[k].probe_model = refine_options.probe_model;
            out[k].value = labelizer_pair_score_single(out[k].joined_label_score,
                                                       out[k].distance,
                                                       options.forster_radius);
        }
        lf_erase(&out, drop);
        std::sort(out.begin(), out.end(), lf_by_score);
    }
    return out;
}

std::vector<LabelizerFRETPairScore> labelizer_pair_scores_two_states(
        const std::string& pdb_path_1, const std::string& pdb_path_2,
        const std::map<std::string, double>& label_scores_1,
        const std::map<std::string, double>& label_scores_2,
        const LabelizerFRETOptions& options) {
    const LabelizerStructure s1 = labelizer_read_structure(pdb_path_1);
    const LabelizerStructure s2 = labelizer_read_structure(pdb_path_2);
    const std::vector<LfSite> a =
            lf_place_sites(s1, pdb_path_1, label_scores_1, options, options.probe_model);
    const std::vector<LfSite> b =
            lf_place_sites(s2, pdb_path_2, label_scores_2, options, options.probe_model);

    // Positions are matched across the two files by CHAIN AND residue number.
    //
    // The reference matches on the residue number alone (fret_score.py:512),
    // and so did this function: `std::map<int, std::size_t>` keyed on
    // `seq_id`. On a multimer that collides -- residue 100 of chains A, B and
    // C are one key, the last one inserted wins, and an inter-protomer pair
    // gets the SAME site on both sides of the second state, so `distance_2`
    // comes back 0 and the score becomes jls*|E(d1) - 1|. Silently, for every
    // pair. A homodimer screen, where the only measurable distance is
    // i(A)-i(B), could not be done at all.
    //
    // #LabelizerFRETOptions::chain_map covers the case the old comment was reaching
    // for -- two files that name the same chain differently.
    std::map<std::string, std::size_t> by_site;
    for (std::size_t k = 0; k < b.size(); ++k) {
        const LabelizerResidue& r = s2.residues[b[k].residue];
        by_site[labelizer_residue_key(r.chain, r.seq_id, r.insertion_code)] = k;
    }

    std::vector<LabelizerFRETPairScore> out;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const LabelizerResidue& ri = s1.residues[a[i].residue];
        const std::string ki =
                labelizer_residue_key(lf_mapped_chain(options, ri.chain), ri.seq_id,
                                      ri.insertion_code);
        if (!by_site.count(ki)) continue;
        for (std::size_t j = i + 1; j < a.size(); ++j) {
            const LabelizerResidue& rj = s1.residues[a[j].residue];
            if (!lf_chains_wanted(options, ri.chain, rj.chain) &&
                !lf_chains_wanted(options, rj.chain, ri.chain))
                continue;
            const std::string kj =
                    labelizer_residue_key(lf_mapped_chain(options, rj.chain), rj.seq_id,
                                          rj.insertion_code);
            if (!by_site.count(kj)) continue;

            const LfSite& bi = b[by_site[ki]];
            const LfSite& bj = b[by_site[kj]];
            std::vector<double> ls;
            ls.push_back(label_scores_1.find(a[i].key)->second);
            ls.push_back(label_scores_1.find(a[j].key)->second);
            ls.push_back(label_scores_2.find(bi.key)->second);
            ls.push_back(label_scores_2.find(bj.key)->second);

            LabelizerFRETPairScore p;
            p.asym_id_1 = ri.chain; p.seq_id_1 = ri.seq_id;
            p.insertion_code_1 = ri.insertion_code;
            p.asym_id_2 = rj.chain; p.seq_id_2 = rj.seq_id;
            p.insertion_code_2 = rj.insertion_code;
            p.joined_label_score = labelizer_joined_label_score(ls, options.model);
            p.distance = lf_pair_distance(a[i], a[j], options);
            p.distance_2 = lf_pair_distance(bi, bj, options);
            p.probe_model = options.probe_model;
            p.value = labelizer_pair_score_double(p.joined_label_score, p.distance,
                                           p.distance_2, options.forster_radius);
            out.push_back(p);
        }
    }
    std::sort(out.begin(), out.end(), lf_by_score);

    // Refine the best few in both conformations, as the single-state screen
    // does: the sites of those pairs are rebuilt with the refinement's model
    // in each structure, and both distances and the score are recomputed.
    if (lf_refines(options)) {
        const std::size_t n =
                std::min(static_cast<std::size_t>(options.n_refine), out.size());
        std::set<std::string> wanted_1, wanted_2;
        for (std::size_t k = 0; k < n; ++k) {
            wanted_1.insert(labelizer_residue_key(out[k].asym_id_1, out[k].seq_id_1,
                                                  out[k].insertion_code_1));
            wanted_1.insert(labelizer_residue_key(out[k].asym_id_2, out[k].seq_id_2,
                                                  out[k].insertion_code_2));
            wanted_2.insert(labelizer_residue_key(lf_mapped_chain(options, out[k].asym_id_1),
                                                  out[k].seq_id_1, out[k].insertion_code_1));
            wanted_2.insert(labelizer_residue_key(lf_mapped_chain(options, out[k].asym_id_2),
                                                  out[k].seq_id_2, out[k].insertion_code_2));
        }
        const std::map<std::string, LfSite> refined_1 =
                lf_refined_sites(s1, pdb_path_1, label_scores_1, wanted_1, options);
        const std::map<std::string, LfSite> refined_2 =
                lf_refined_sites(s2, pdb_path_2, label_scores_2, wanted_2, options);
        const LabelizerFRETOptions refine_options = lf_refine_options(options);
        std::vector<bool> drop(out.size(), false);
        for (std::size_t k = 0; k < n; ++k) {
            LabelizerFRETPairScore& p = out[k];
            const LfSite* a1 = lf_find(refined_1, p.asym_id_1, p.seq_id_1, p.insertion_code_1);
            const LfSite* b1 = lf_find(refined_1, p.asym_id_2, p.seq_id_2, p.insertion_code_2);
            const LfSite* a2 = lf_find(refined_2, lf_mapped_chain(options, p.asym_id_1),
                                       p.seq_id_1, p.insertion_code_1);
            const LfSite* b2 = lf_find(refined_2, lf_mapped_chain(options, p.asym_id_2),
                                       p.seq_id_2, p.insertion_code_2);
            if (!a1 || !b1 || !a2 || !b2) {
                drop[k] = true;
                continue;
            }
            p.distance = lf_pair_distance(*a1, *b1, refine_options);
            p.distance_2 = lf_pair_distance(*a2, *b2, refine_options);
            p.probe_model = refine_options.probe_model;
            p.value = labelizer_pair_score_double(p.joined_label_score, p.distance,
                                                  p.distance_2, options.forster_radius);
        }
        lf_erase(&out, drop);
        std::sort(out.begin(), out.end(), lf_by_score);
    }
    return out;
}

int labelizer_cbeta_difference_map(const LabelizerStructure& s1, const LabelizerStructure& s2,
                            double** out_view, int* n_out_view,
                            const std::string& chain) {
    std::map<int, LfPoint> p1, p2;
    for (int pass = 0; pass < 2; ++pass) {
        const LabelizerStructure& s = pass == 0 ? s1 : s2;
        std::map<int, LfPoint>& into = pass == 0 ? p1 : p2;
        for (std::size_t i = 0; i < s.residues.size(); ++i) {
            // The matrix is indexed by residue number alone, so on a multimer
            // every chain lands on the same row and the last one wins. Taking
            // one chain is the only reading of this map that means anything.
            if (!chain.empty() && s.residues[i].chain != chain) continue;
            // one row per residue number: 52A and 52B are left out, not
            // folded onto 52
            if (!s.residues[i].insertion_code.empty()) continue;
            double* cb = 0;
            int n = 0;
            labelizer_cbeta_position(s, static_cast<int>(i), &cb, &n);
            if (n == 3) into[s.residues[i].seq_id] = LfPoint(cb[0], cb[1], cb[2]);
            std::free(cb);
        }
    }
    if (p1.empty() || p2.empty()) {
        internal::new_double_view(0, out_view, n_out_view);
        return 0;
    }
    const int lo = std::min(p1.begin()->first, p2.begin()->first);
    const int hi = std::max(p1.rbegin()->first, p2.rbegin()->first);
    const std::size_t n = static_cast<std::size_t>(hi - lo + 1);

    double* m = internal::new_double_view(n * n, out_view, n_out_view);
    if (!m) return lo;
    for (int i = lo; i <= hi; ++i) {
        for (int j = lo; j <= hi; ++j) {
            if (!p1.count(i) || !p1.count(j) || !p2.count(i) || !p2.count(j))
                continue;
            // A residue missing from either structure stays zero: there is no
            // change to report, and inventing one would be worse.
            m[static_cast<std::size_t>(i - lo) * n + (j - lo)] =
                    lf_distance(p2[i], p2[j]) - lf_distance(p1[i], p1[j]);
        }
    }
    return lo;
}

IMPBFF_END_NAMESPACE
