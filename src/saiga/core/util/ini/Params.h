/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once


#include "saiga/core/math/Quaternion.h"
#include "saiga/core/math/Types.h"
#include "saiga/core/util/assert.h"
#include "saiga/core/util/commandLineArguments.h"
#include "saiga/core/util/ini/ParamsReduced.h"

#include "ini.h"

#include <cmath>
#include <limits>

#include <type_traits>


namespace Saiga
{
struct IniFileParamIterator
{
    Saiga::SimpleIni* ini = nullptr;

    template <typename T>
    void SaigaParam(std::string section, T& variable, T default_value, std::string name, std::string comment = "")
    {
        variable = ReadWriteIni(*ini, variable, section, name, comment);
    }

    template <typename T>
    void SaigaParamList(std::string section, T& variable, T default_value, std::string name, char sep,
                        std::string comment = "")
    {
        // INI_GETADD_LIST_COMMENT(*ini, name.c_str(), variable, sep, comment);
        variable = ReadWriteIniList(*ini, variable, section, name, comment, sep);
    }
};

struct ApplicationParamIterator
{
    CLI::App* app = nullptr;

    template <typename T>
    void SaigaParam(std::string section, T& variable, T default_value, std::string name, std::string comment = "")
    {
        app->add_option("--" + section + "." + name, variable, comment, true);
    }

    void SaigaParam(std::string section, std::filesystem::path& variable, std::filesystem::path default_value,
                    std::string name, std::string comment)
    {
        auto call_back = [&variable](const std::string& result)
        {
            variable = string_to_path(result);
            return true;
        };

        app->add_option_function<std::string>("--" + section + "." + name, call_back, comment);
    }

    template <typename T>
    void SaigaParamList(std::string section, T& variable, T default_value, std::string name, char sep,
                        std::string comment = "")
    {
        if (sep == ' ')
        {
            // app->add_option("--" + name, *variable, comment, true);
        }
    }

    template <typename _Scalar, int _Rows, int _Cols>
    void SaigaParamList(std::string section, Matrix<_Scalar, _Rows, _Cols>& variable,
                        Matrix<_Scalar, _Rows, _Cols> default_value, std::string name, char sep,
                        std::string comment = "")
    {
        if (sep == ' ')
        {
            // Returning false lets CLI11 report the invalid value instead of storing 0.
            auto call_back = [&variable](const std::vector<std::string>& result) -> bool
            {
                if (result.size() != _Rows * _Cols) return false;
                Matrix<_Scalar, _Rows, _Cols> tmp;
                for (int i = 0; i < _Rows; ++i)
                {
                    for (int j = 0; j < _Cols; ++j)
                    {
                        double v;
                        if (!Saiga::ParseNumber(result[i * _Cols + j], v)) return false;
                        if constexpr (std::is_integral_v<_Scalar>)
                        {
                            // 2^digits is max + 1, exact as double. Also false for nan.
                            const double bound = std::ldexp(1.0, std::numeric_limits<_Scalar>::digits);
                            if (!(v < bound && v >= (std::is_signed_v<_Scalar> ? -bound : 0.0))) return false;
                        }
                        tmp(i, j) = _Scalar(v);
                    }
                }
                variable = tmp;
                return true;
            };
            auto call_back2 = []() -> std::string { return ""; };

            CLI::Option* options = app->add_option("--" + section + "." + name, call_back, comment, true, call_back2);
            options->type_size(1);
            options->expected(_Rows * _Cols);
        }
    }

    template <typename _Scalar>
    void SaigaParamList(std::string section, Quaternion<_Scalar>& variable, Quaternion<_Scalar> default_value,
                        std::string name, char sep, std::string comment = "")
    {
        if (sep == ' ')
        {
            auto call_back = [&variable](const std::vector<std::string>& result) -> bool
            {
                if (result.size() != 4) return false;

                Matrix<_Scalar, 4, 1> coeffs;
                for (int i = 0; i < 4; ++i)
                {
                    double v;
                    if (!Saiga::ParseNumber(result[i], v)) return false;
                    coeffs(i) = _Scalar(v);
                }
                variable = Quaternion<_Scalar>(coeffs);
                return true;
            };
            auto call_back2 = []() -> std::string { return ""; };

            CLI::Option* options = app->add_option("--" + section + "." + name, call_back, comment, true, call_back2);
            options->type_size(1);
            options->expected(4);
        }
    }

    template <typename T>
    void SaigaParamList(std::string section, std::vector<T>& variable, std::vector<T> default_value, std::string name,
                        char sep, std::string comment = "")
    {
        // if (sep == ' ')
        {
            app->add_option("--" + section + "." + name, variable, comment, true);
        }
    }

    void SaigaParamList(std::string section, std::vector<std::filesystem::path>& variable,
                        std::vector<std::filesystem::path> default_value, std::string name, char sep,
                        std::string comment)
    {
        // if (sep == ' ')
        {
            auto call_back = [&variable](const std::vector<std::string>& result)
            {
                variable.clear();
                variable.reserve(result.size());
                for (const std::string& s : result)
                {
                    variable.push_back(string_to_path(s));
                }
                return true;
            };

            app->add_option_function<std::vector<std::string>>("--" + section + "." + name, call_back, comment);
        }
    }
};

struct TablePrintParamIterator
{
    std::ostream& strm;
    int column_width = 15;

    TablePrintParamIterator(std::ostream& strm, int cw) : strm(strm), column_width(cw) {}

    template <typename T>
    void SaigaParam(std::string section, T& variable, T default_value, std::string name, std::string comment = "")
    {
        strm << std::left << std::setw(column_width) << name << std::right << variable << "\n";
    }

    void SaigaParam(std::string section, std::filesystem::path& variable, std::filesystem::path default_value,
                    std::string name, std::string comment = "")
    {
        strm << std::left << std::setw(column_width) << name << std::right << variable.u8string() << "\n";
    }

    template <typename _Scalar, int _Rows, int _Cols>
    void SaigaParamList(std::string section, Matrix<_Scalar, _Rows, _Cols>& variable,
                        Matrix<_Scalar, _Rows, _Cols> default_value, std::string name, char sep,
                        std::string comment = "")
    {
        strm << std::left << std::setw(column_width) << name << std::right;
        for (int i = 0; i < _Rows; ++i)
        {
            for (int j = 0; j < _Cols; ++j)
            {
                strm << variable(i, j) << " ";
            }
        }
        strm << "\n";
    }

    template <typename _Scalar>
    void SaigaParamList(std::string section, Quaternion<_Scalar>& variable, Quaternion<_Scalar> default_value,
                        std::string name, char sep, std::string comment = "")
    {
        Matrix<_Scalar, 4, 1> coeffs         = variable.coeffs();
        Matrix<_Scalar, 4, 1> default_coeffs = default_value.coeffs();

        SaigaParamList(section, coeffs, default_coeffs, name, sep, comment);
    }

    template <typename T>
    void SaigaParamList(std::string section, T& variable, T default_value, std::string name, char sep,
                        std::string comment = "")
    {
        strm << std::left << std::setw(column_width) << name << std::right << "(skipped)" << "\n";
    }
};
}  // namespace Saiga


#define SAIGA_PARAM_STRUCT_FUNCTIONS                                    \
    void Load(CLI::App& app)                                            \
    {                                                                   \
        Saiga::ApplicationParamIterator appit;                          \
        appit.app = &app;                                               \
        Params(&appit);                                                 \
    }                                                                   \
                                                                        \
                                                                        \
    virtual void Load(const std::filesystem::path& file)                \
    {                                                                   \
        Saiga::SimpleIni ini_;                                          \
        ini_.LoadFile(file.c_str());                                    \
        Saiga::IniFileParamIterator iniit;                              \
        iniit.ini = &ini_;                                              \
        Params(&iniit);                                                 \
        if (ini_.changed()) ini_.SaveFile(file.c_str());                \
    }                                                                   \
                                                                        \
                                                                        \
    virtual void Save(const std::filesystem::path& file) const          \
    {                                                                   \
        Saiga::SimpleIni ini_;                                          \
        ini_.LoadFile(file.c_str());                                    \
        Saiga::IniFileParamIterator iniit;                              \
        iniit.ini = &ini_;                                              \
        auto cpy  = *this;                                              \
        cpy.Params(&iniit);                                             \
        ini_.SaveFile(file.c_str());                                    \
    }                                                                   \
    virtual void Print(std::ostream& strm, int column_width = 30) const \
    {                                                                   \
        Saiga::TablePrintParamIterator tableit(strm, column_width);     \
        strm << "[" << name_ << "]\n";                                  \
        auto cpy = *this;                                               \
        cpy.Params(&tableit);                                           \
    }


#define SAIGA_PARAM_STRUCT_FUNCTIONS_NAMED(name)                    \
    void name::Load(CLI::App& app)                                  \
    {                                                               \
        Saiga::ApplicationParamIterator appit;                      \
        appit.app = &app;                                           \
        Params(&appit);                                             \
    }                                                               \
                                                                    \
                                                                    \
    void name::Load(const std::filesystem::path& file)              \
    {                                                               \
        Saiga::SimpleIni ini_;                                      \
        ini_.LoadFile(file.c_str());                                \
        Saiga::IniFileParamIterator iniit;                          \
        iniit.ini = &ini_;                                          \
        Params(&iniit);                                             \
        if (ini_.changed()) ini_.SaveFile(file.c_str());            \
    }                                                               \
                                                                    \
                                                                    \
    void name::Save(const std::filesystem::path& file) const        \
    {                                                               \
        Saiga::SimpleIni ini_;                                      \
        ini_.LoadFile(file.c_str());                                \
        Saiga::IniFileParamIterator iniit;                          \
        iniit.ini = &ini_;                                          \
        auto cpy  = *this;                                          \
        cpy.Params(&iniit);                                         \
        ini_.SaveFile(file.c_str());                                \
    }                                                               \
    void name::Print(std::ostream& strm, int column_width) const    \
    {                                                               \
        Saiga::TablePrintParamIterator tableit(strm, column_width); \
        strm << "[" << name_ << "]\n";                              \
        auto cpy = *this;                                           \
        cpy.Params(&tableit);                                       \
    }
