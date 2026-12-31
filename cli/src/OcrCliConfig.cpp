#include "OcrCliConfig.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <fstream>
#include <iostream>

using json = nlohmann::json;
namespace fs = std::filesystem;

static std::string pathToText( const fs::path &p ) {
#ifdef _WIN32
    return p.u8string();
#else
    return p.string();
#endif
}

bool loadConfigFromFile( const fs::path &path, OcrCliConfig &cfg, std::string &err ) {
    std::ifstream ifs( path );
    if ( !ifs.is_open() ) {
        err = "无法打开配置文件: " + pathToText( path );
        return false;
    }

    json j;
    try {
        j = json::parse( ifs );
    } catch ( const json::parse_error &e ) {
        err = std::string( "JSON解析失败: " ) + e.what();
        return false;
    }

    if ( j.contains( "modelRoot" ) && j["modelRoot"].is_string() )
        cfg.modelRoot = j["modelRoot"].get<std::string>();
    if ( j.contains( "textModel" ) && j["textModel"].is_string() )
        cfg.textModel = j["textModel"].get<std::string>();
    if ( j.contains( "clsModel" ) && j["clsModel"].is_string() )
        cfg.clsModel = j["clsModel"].get<std::string>();
    if ( j.contains( "layoutModel" ) && j["layoutModel"].is_string() )
        cfg.layoutModel = j["layoutModel"].get<std::string>();
    if ( j.contains( "tableAlgo" ) && j["tableAlgo"].is_string() )
        cfg.tableAlgo = j["tableAlgo"].get<std::string>();
    if ( j.contains( "tableModel" ) && j["tableModel"].is_string() )
        cfg.tableModel = j["tableModel"].get<std::string>();
    if ( j.contains( "tableWirelessModel" ) && j["tableWirelessModel"].is_string() )
        cfg.tableWirelessModel = j["tableWirelessModel"].get<std::string>();
    if ( j.contains( "tableWiredModel" ) && j["tableWiredModel"].is_string() )
        cfg.tableWiredModel = j["tableWiredModel"].get<std::string>();
    if ( j.contains( "tableClsModel" ) && j["tableClsModel"].is_string() )
        cfg.tableClsModel = j["tableClsModel"].get<std::string>();
    if ( j.contains( "plateModel" ) && j["plateModel"].is_string() )
        cfg.plateModel = j["plateModel"].get<std::string>();
    if ( j.contains( "mode" ) && j["mode"].is_string() )
        cfg.mode = j["mode"].get<std::string>();
    if ( j.contains( "device" ) && j["device"].is_string() )
        cfg.device = j["device"].get<std::string>();
    if ( j.contains( "deviceId" ) && j["deviceId"].is_number_integer() )
        cfg.deviceId = j["deviceId"].get<int>();
    if ( j.contains( "maxSideLen" ) && j["maxSideLen"].is_number_integer() )
        cfg.maxSideLen = j["maxSideLen"].get<int>();
    if ( j.contains( "limitType" ) && j["limitType"].is_string() )
        cfg.limitType = j["limitType"].get<std::string>();
    if ( j.contains( "boxScoreThresh" ) && j["boxScoreThresh"].is_number() )
        cfg.boxScoreThresh = j["boxScoreThresh"].get<float>();
    if ( j.contains( "boxThresh" ) && j["boxThresh"].is_number() )
        cfg.boxThresh = j["boxThresh"].get<float>();
    if ( j.contains( "unClipRatio" ) && j["unClipRatio"].is_number() )
        cfg.unClipRatio = j["unClipRatio"].get<float>();
    if ( j.contains( "dilation" ) && j["dilation"].is_number_integer() )
        cfg.dilation = j["dilation"].get<int>();
    if ( j.contains( "scoreMode" ) && j["scoreMode"].is_string() )
        cfg.scoreMode = j["scoreMode"].get<std::string>();
    if ( j.contains( "boxType" ) && j["boxType"].is_string() )
        cfg.boxType = j["boxType"].get<std::string>();
    if ( j.contains( "spaceChar" ) && j["spaceChar"].is_number_integer() )
        cfg.spaceChar = j["spaceChar"].get<int>();
    if ( j.contains( "recBatchNum" ) && j["recBatchNum"].is_number_integer() )
        cfg.recBatchNum = j["recBatchNum"].get<int>();
    if ( j.contains( "dropScore" ) && j["dropScore"].is_number() )
        cfg.dropScore = j["dropScore"].get<float>();
    if ( j.contains( "clsBatchNum" ) && j["clsBatchNum"].is_number_integer() )
        cfg.clsBatchNum = j["clsBatchNum"].get<int>();
    if ( j.contains( "clsThresh" ) && j["clsThresh"].is_number() )
        cfg.clsThresh = j["clsThresh"].get<float>();

    return true;
}

bool saveConfigToFile( const fs::path &path, const OcrCliConfig &cfg, std::string &err ) {
    json j;
    j["modelRoot"] = cfg.modelRoot;
    j["textModel"] = cfg.textModel;
    j["clsModel"] = cfg.clsModel;
    j["layoutModel"] = cfg.layoutModel;
    j["tableAlgo"] = cfg.tableAlgo;
    j["tableModel"] = cfg.tableModel;
    j["tableWirelessModel"] = cfg.tableWirelessModel;
    j["tableWiredModel"] = cfg.tableWiredModel;
    j["tableClsModel"] = cfg.tableClsModel;
    j["plateModel"] = cfg.plateModel;
    j["mode"] = cfg.mode;
    j["device"] = cfg.device;
    j["deviceId"] = cfg.deviceId;
    j["maxSideLen"] = cfg.maxSideLen;
    j["limitType"] = cfg.limitType;
    j["boxScoreThresh"] = std::round( static_cast<double>( cfg.boxScoreThresh ) * 1000 ) / 1000;
    j["boxThresh"] = std::round( static_cast<double>( cfg.boxThresh ) * 1000 ) / 1000;
    j["unClipRatio"] = std::round( static_cast<double>( cfg.unClipRatio ) * 1000 ) / 1000;
    j["dilation"] = cfg.dilation;
    j["scoreMode"] = cfg.scoreMode;
    j["boxType"] = cfg.boxType;
    j["spaceChar"] = cfg.spaceChar;
    j["recBatchNum"] = cfg.recBatchNum;
    j["dropScore"] = std::round( static_cast<double>( cfg.dropScore ) * 1000 ) / 1000;
    j["clsBatchNum"] = cfg.clsBatchNum;
    j["clsThresh"] = std::round( static_cast<double>( cfg.clsThresh ) * 1000 ) / 1000;

    std::ofstream ofs( path );
    if ( !ofs.is_open() ) {
        err = "无法写入配置文件: " + pathToText( path );
        return false;
    }
    ofs << j.dump( 4 ) << std::endl;
    return true;
}