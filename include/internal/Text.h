/**
 *  \file IMP/bff/internal/Text.h
 *  \brief The string and file helpers shared by this module's readers.
 *
 *  Extension dispatch must not depend on which file the caller sits in, so
 *  `ends_with` is case-insensitive here and everywhere: `LIB.BCIF` is a
 *  trajectory and `X.PDB` is a structure.
 *
 *  Copyright 2007-2026 IMP Inventors. All rights reserved.
 */

#ifndef IMPBFF_INTERNAL_TEXT_H
#define IMPBFF_INTERNAL_TEXT_H

#include <IMP/bff/bff_config.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <limits>
#include <string>
#include <sys/stat.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <direct.h>
#else
#include <dirent.h>
#endif

IMPBFF_BEGIN_INTERNAL_NAMESPACE

//! Case-insensitive suffix test, for dispatching on a file extension.
/*! \p tail is compared in lower case, so it must be written that way:
    `ends_with(path, ".pdb")` matches `X.pdb`, `X.PDB` and `X.Pdb`. */
inline bool ends_with(const std::string& s, const std::string& tail) {
    if (s.size() < tail.size()) return false;
    for (std::size_t i = 0; i < tail.size(); ++i) {
        const char c = static_cast<char>(
                std::tolower(static_cast<unsigned char>(
                        s[s.size() - tail.size() + i])));
        if (c != tail[i]) return false;
    }
    return true;
}

//! `s` without leading or trailing whitespace; empty when it is all space.
/*! The whitespace set is the C one (` \t\n\r\f\v`), which is the wider of the
    two that were in use -- the readers that trimmed only ` \t\r\n` cannot see
    a form feed or a vertical tab in the formats they parse. */
inline std::string trimmed(const std::string& s) {
    static const char* space = " \t\n\r\f\v";
    const std::size_t a = s.find_first_not_of(space);
    if (a == std::string::npos) return std::string();
    return s.substr(a, s.find_last_not_of(space) - a + 1);
}

//! A residue number as written with its insertion code: `"52"`, `"52A"`, `"-3"`.
/*! The number, then at most one letter, the insertion code (ConSurf's
    `THR52A:A`, labelizer's `A52A`). False when \p text is anything else. */
inline bool residue_number_and_insertion_code(const std::string& text, int* number,
                                              std::string* insertion_code) {
    std::size_t end = text.size();
    if (end > 0 && std::isalpha(static_cast<unsigned char>(text[end - 1]))) --end;
    std::size_t i = (end > 0 && text[0] == '-') ? 1 : 0;
    if (i >= end) return false;
    for (std::size_t k = i; k < end; ++k)
        if (!std::isdigit(static_cast<unsigned char>(text[k]))) return false;
    *number = std::atoi(text.substr(0, end).c_str());
    *insertion_code = text.substr(end);
    return true;
}

//! Whether the path names something that can be stat'ed.
inline bool file_exists(const std::string& path) {
    struct stat info;
    return stat(path.c_str(), &info) == 0;
}

//! Create a directory (and its parents); no error when it is already there.
inline void make_directory(const std::string& path) {
    if (path.empty() || file_exists(path)) return;
    const std::size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        make_directory(path.substr(0, slash));
    }
#ifdef _WIN32
    _mkdir(path.c_str());
#else
    ::mkdir(path.c_str(), 0755);
#endif
}

//! The entries directly in \p path, split into files and directories, each
//! sorted by name; `.` and `..` left out. Nothing is appended when \p path is
//! not a directory. Portable: MSVC has no `<dirent.h>`.
inline void directory_listing(const std::string& path, std::vector<std::string>& files,
                              std::vector<std::string>& dirs) {
    const std::string dir = path.empty() ? std::string(".") : path;
    std::vector<std::string> f, d;
#ifdef _WIN32
    WIN32_FIND_DATAA data;
    HANDLE handle = FindFirstFileA((dir + "\\*").c_str(), &data);
    if (handle == INVALID_HANDLE_VALUE) return;
    do {
        const std::string name = data.cFileName;
        if (name == "." || name == "..") continue;
        if (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) d.push_back(name);
        else f.push_back(name);
    } while (FindNextFileA(handle, &data));
    FindClose(handle);
#else
    DIR* handle = opendir(dir.c_str());
    if (handle == NULL) return;
    for (struct dirent* entry = readdir(handle); entry != NULL; entry = readdir(handle)) {
        const std::string name = entry->d_name;
        if (name == "." || name == "..") continue;
        struct stat info;
        if (stat((dir + "/" + name).c_str(), &info) != 0) continue;
        if ((info.st_mode & S_IFMT) == S_IFDIR) d.push_back(name);
        else f.push_back(name);
    }
    closedir(handle);
#endif
    std::sort(f.begin(), f.end());
    std::sort(d.begin(), d.end());
    files.insert(files.end(), f.begin(), f.end());
    dirs.insert(dirs.end(), d.begin(), d.end());
}

//! The files directly in \p path with the given lower-case suffix, sorted.
/*! Empty when \p path is not a directory, which is how a caller tells a
    directory of structures from one structure. \p path may be empty, which
    lists the working directory. */
inline std::vector<std::string> directory_entries(const std::string& path,
                                                  const std::string& suffix) {
    const std::string dir = path.empty() ? std::string(".") : path;
    std::vector<std::string> out;
#ifdef _WIN32
    WIN32_FIND_DATAA data;
    HANDLE handle = FindFirstFileA((dir + "\\*").c_str(), &data);
    if (handle == INVALID_HANDLE_VALUE) return out;
    do {
        const std::string name = data.cFileName;
        if (name == "." || name == "..") continue;
        if (!ends_with(name, suffix)) continue;
        out.push_back(path.empty() ? name : path + "/" + name);
    } while (FindNextFileA(handle, &data));
    FindClose(handle);
#else
    DIR* d = opendir(dir.c_str());
    if (d == NULL) return out;
    for (struct dirent* entry = readdir(d); entry != NULL;
         entry = readdir(d)) {
        const std::string name = entry->d_name;
        if (name == "." || name == "..") continue;
        if (!ends_with(name, suffix)) continue;
        out.push_back(path.empty() ? name : path + "/" + name);
    }
    closedir(d);
#endif
    std::sort(out.begin(), out.end());
    return out;
}

//! Upper-cased, byte by byte. Atom, residue and chain names are compared
//! case-insensitively wherever a file may disagree with a selector.
inline std::string upper(std::string s) {
    for (auto& c : s) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    return s;
}

//! A quiet NaN, spelled once.
inline double nan_value() {
    return std::numeric_limits<double>::quiet_NaN();
}

IMPBFF_END_INTERNAL_NAMESPACE

#endif /* IMPBFF_INTERNAL_TEXT_H */
