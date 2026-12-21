/**
 *  \file IMP/bff/internal/CommandLineSubs.h
 *  \brief What the compiled command line's groups share.
 *
 *  One group per former `bin/` program, one source file per group:
 *  `src/CommandLine<Group>.cpp` for the core, `src/imp/CommandLine<Group>.cpp`
 *  for the groups that need IMP. Each file exposes one `add_*` function that
 *  hangs its subcommands on the root app; `src/CommandLine.cpp` calls them and
 *  owns the exit codes.
 *
 *  The module build is a unity build (every `src/*.cpp` is one translation
 *  unit), so a group's private helpers live in a *named* namespace of its
 *  own, never in an anonymous one -- two anonymous `read_weights` in two
 *  files are one redefinition there.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */

#ifndef IMPBFF_INTERNAL_COMMANDLINESUBS_H
#define IMPBFF_INTERNAL_COMMANDLINESUBS_H

#include <IMP/bff/bff_config.h>

#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <IMP/bff/internal/CLI11.h>
#include <IMP/bff/internal/json.h>

//! True when the IMP connection layer (src/imp/) is compiled in.
/*! The module build always has it; the standalone build only with
    IMPBFF_WITH_IMP. */
#if defined(IMPBFF_WITH_IMP) || !defined(IMPBFF_STANDALONE)
#  define IMPBFF_CLI_HAS_IMP_LAYER 1
#else
#  define IMPBFF_CLI_HAS_IMP_LAYER 0
#endif

IMPBFF_BEGIN_INTERNAL_NAMESPACE

namespace cli {

//! A sub's own failure: printed as `imp_bff <sub>: <message>`, exit 1.
struct SubError : std::runtime_error {
  explicit SubError(const std::string& what) : std::runtime_error(what) {}
};

//! End the sub with a given exit code; a non-empty message goes to stderr
//! with the usual `imp_bff <sub>: ` prefix.
struct SubExit : SubError {
  int code;
  SubExit(int c, const std::string& what = std::string()) : SubError(what), code(c) {}
};

//! The `imp_bff <sub>: ` prefix of the running sub, for notes on stderr.
IMPBFFEXPORT std::string sub_prefix();

//! pathlib's `suffix`: the last `.xxx` of the file name, or empty.
inline std::string path_suffix(const std::string& path) {
  const std::size_t slash = path.find_last_of("/\\");
  const std::size_t start = slash == std::string::npos ? 0 : slash + 1;
  const std::size_t dot = path.find_last_of('.');
  if (dot == std::string::npos || dot <= start || dot + 1 == path.size()) return std::string();
  return path.substr(dot);
}

//! pathlib's `with_suffix(s)`: replace the last suffix (or append).
inline std::string path_with_suffix(const std::string& path, const std::string& s) {
  const std::string old = path_suffix(path);
  return path.substr(0, path.size() - old.size()) + s;
}

//! os.path.abspath: absolute, with `.` and `..` folded, no symlinks resolved.
IMPBFFEXPORT std::string path_abs(const std::string& path);
//! os.path.relpath(path, start), both made absolute first.
IMPBFFEXPORT std::string path_rel(const std::string& path, const std::string& start);
//! os.path.dirname
inline std::string path_dirname(const std::string& path) {
  const std::size_t slash = path.find_last_of("/\\");
  if (slash == std::string::npos) return std::string();
  return slash == 0 ? std::string("/") : path.substr(0, slash);
}
//! `p` starts with a Windows drive letter, e.g. "C:...". Recognized here too,
//! not only via a leading `/` or `\`: an absolute `b` glued onto `a` instead
//! of replacing it produces a path that opens nothing
//! ("D:\a\...\/C:\Users\...").
inline bool path_has_drive(const std::string& p) {
  return p.size() > 1 && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':';
}
//! os.path.join(a, b)
inline std::string path_join(const std::string& a, const std::string& b) {
  if (a.empty() || (!b.empty() && (b[0] == '/' || b[0] == '\\' || path_has_drive(b))))
    return b;
  const char last = a[a.size() - 1];
  return (last == '/' || last == '\\') ? a + b : a + "/" + b;
}
//! os.path.isdir
IMPBFFEXPORT bool path_is_dir(const std::string& path);

//! Name the running sub, for the error prefix. Groups call it first thing.
IMPBFFEXPORT void set_current_sub(const std::string& name);

//! The last path component.
inline std::string basename_of(const std::string& path) {
  const std::size_t slash = path.find_last_of("/\\");
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

//! A whole file as a string; SubError when it cannot be read.
inline std::string read_text_file(const std::string& path) {
  std::ifstream in(path.c_str(), std::ios::binary);
  if (!in) throw SubError(path + ": cannot read");
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

//! A residue as a command line spells it: `52`, or `52A` for residue 52
//! with insertion code A (the residue between 52 and 53).
/*! Writes the number and the code (empty for none); a ValidationError for
    anything else. */
inline void parse_residue_text(const std::string& text, int* number,
                               std::string* insertion_code) {
  std::size_t end = text.size();
  if (end > 0 && std::isalpha(static_cast<unsigned char>(text[end - 1]))) --end;
  std::size_t i = (end > 0 && text[0] == '-') ? 1 : 0;
  bool digits = i < end;
  for (std::size_t k = i; k < end; ++k)
    digits = digits && std::isdigit(static_cast<unsigned char>(text[k]));
  if (!digits) {
    throw CLI::ValidationError("'" + text + "' is not a residue number "
                               "(52, or 52A with an insertion code)");
  }
  *number = std::atoi(text.substr(0, end).c_str());
  *insertion_code = text.substr(end);
}

//! An option taking one residue, `52` or `52A`, into \p number and
//! \p insertion_code.
inline CLI::Option* add_residue_option(CLI::App* sub, const std::string& name,
                                       int* number, std::string* insertion_code,
                                       const std::string& help) {
  return sub->add_option_function<std::string>(
      name,
      [number, insertion_code](const std::string& v) {
        parse_residue_text(v, number, insertion_code);
      },
      help);
}

//! The same for a repeated option: one number and one code per occurrence.
inline CLI::Option* add_residues_option(CLI::App* sub, const std::string& name,
                                        std::vector<int>* numbers,
                                        std::vector<std::string>* insertion_codes,
                                        const std::string& help) {
  return sub->add_option_function<std::vector<std::string> >(
      name,
      [numbers, insertion_codes](const std::vector<std::string>& v) {
        numbers->clear();
        insertion_codes->clear();
        for (std::size_t i = 0; i < v.size(); ++i) {
          int n = 0;
          std::string code;
          parse_residue_text(v[i], &n, &code);
          numbers->push_back(n);
          insertion_codes->push_back(code);
        }
      },
      help);
}

//! printf into a std::string.
IMPBFFEXPORT std::string format(const char* fmt, ...);

//! One JSON value, as Python's `json.dumps` spells it: shortest round-trip
//! floats with a `.0` on integral values, `NaN`/`Infinity` for the
//! non-finite, strings escaped.
IMPBFFEXPORT std::string json_float(double v);
IMPBFFEXPORT std::string json_string(const std::string& s);

//! `json.dumps(value, indent=indent)` for a parsed value; `indent < 0` is
//! Python's compact form (`", "`, `": "`). Object keys come out in the order
//! the value holds them, which for nlohmann is sorted.
IMPBFFEXPORT std::string json_dump_python(const nlohmann::json& value, int indent = -1,
                                          int depth = 0);

//! A JSON object printed as `json.dumps(obj, indent=2)` prints a dict built in
//! insertion order -- the programs' `--json` output, key for key.
class IMPBFFEXPORT OrderedJson {
 public:
  OrderedJson& raw(const std::string& key, const std::string& json_text);
  OrderedJson& str(const std::string& key, const std::string& v) {
    return raw(key, json_string(v));
  }
  OrderedJson& num(const std::string& key, double v) { return raw(key, json_float(v)); }
  OrderedJson& integer(const std::string& key, long v) { return raw(key, format("%ld", v)); }
  OrderedJson& boolean(const std::string& key, bool v) { return raw(key, v ? "true" : "false"); }
  OrderedJson& null(const std::string& key) { return raw(key, "null"); }
  //! A list of already-spelled JSON values.
  OrderedJson& list(const std::string& key, const std::vector<std::string>& items);
  //! The text, at nesting depth \p depth (for an object inside an object).
  std::string dump(int depth = 0) const;

 private:
  std::vector<std::pair<std::string, std::string> > items_;
};

// ---- the groups -----------------------------------------------------------
// Each adds its subcommand(s) to `app`. The values a parse fills live in a
// std::shared_ptr the group's callback captures, so they live exactly as
// long as the app that holds the callback.

//! probe-pdb2cif, traj2bcif, traj2drot
IMPBFFEXPORT void add_trajectory_subs(CLI::App& app);
//! labelizer
IMPBFFEXPORT void add_labelizer_subs(CLI::App& app);
//! fps-distance
IMPBFFEXPORT void add_fps_distance_subs(CLI::App& app);
//! potentials2pto
IMPBFFEXPORT void add_potentials_subs(CLI::App& app);
//! rmsd
IMPBFFEXPORT void add_rmsd_subs(CLI::App& app);
//! `sequence-db`, `sequence-search`, `consurf` (CommandLineSequence.cpp).
IMPBFFEXPORT void add_sequence_subs(CLI::App& app);

#if IMPBFF_CLI_HAS_IMP_LAYER
//! analyze-trajectories, av-vs-rotamer (IMP layer)
IMPBFFEXPORT void add_analysis_subs(CLI::App& app);
//! fps-av (IMP layer)
IMPBFFEXPORT void add_fps_av_subs(CLI::App& app);
//! fps score|dock|refine|screen|convert|project (IMP layer)
IMPBFFEXPORT void add_fps_subs(CLI::App& app);
//! fps-export errors|table|screen (IMP layer)
IMPBFFEXPORT void add_fps_export_subs(CLI::App& app);
//! av-export, openmm, build-system, select-pairs, rotamer r0|predict (IMP layer)
IMPBFFEXPORT void add_modelling_subs(CLI::App& app);
//! dye build-lib|analyze-tc|reconstruct|sample-*|label-fp|label-fusion (IMP layer)
IMPBFFEXPORT void add_dye_subs(CLI::App& app);
//! simulate (IMP layer)
IMPBFFEXPORT void add_simulate_subs(CLI::App& app);
//! dock, dock-errors, flexfit (IMP layer)
IMPBFFEXPORT void add_dock_subs(CLI::App& app);
#endif

}  // namespace cli

IMPBFF_END_INTERNAL_NAMESPACE

#endif  // IMPBFF_INTERNAL_COMMANDLINESUBS_H
