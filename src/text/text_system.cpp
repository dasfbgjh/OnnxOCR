#include "text_system.h"

#include "utils.h"
#include "logger.h"

namespace ocr {

TextSystem::TextSystem( const TextSystemConfig &cfg )
    : use_angle_cls_( cfg.use_angle_cls ),
      use_rapid_orientation_( cfg.use_rapid_orientation ),
      drop_score_( cfg.drop_score ) {

    OCR_LOG_INFO( "ocr", "TextSystem: initializing pipeline (angle_cls=%d, orientation=%d, drop_score=%.2f)",
                  cfg.use_angle_cls, cfg.use_rapid_orientation, cfg.drop_score );

    detector_ = std::make_unique<TextDetector>( cfg.det_cfg );
    recognizer_ = std::make_unique<TextRecognizer>( cfg.rec_cfg );
    if ( use_angle_cls_ )
        classifier_ = std::make_unique<TextClassifier>( cfg.cls_cfg );
    if ( use_rapid_orientation_ )
        orientation_classifier_ = std::make_unique<RapidOrientationClassifier>( cfg.orientation_cfg );

    OCR_LOG_INFO( "ocr", "TextSystem: pipeline initialized" );
}

TextSystem::~TextSystem() = default;

std::vector<TextSystem::Result> TextSystem::run( const cv::Mat &img ) {
    std::vector<Result> results;

    // 1. Text detection
    auto dt_boxes = detector_->detect( img );
    OCR_LOG_DEBUG( "ocr", "TextSystem: detected %d text boxes", static_cast<int>( dt_boxes.size() ) );
    if ( dt_boxes.empty() ) {
        OCR_LOG_DEBUG( "ocr", "TextSystem: no text boxes detected, returning empty" );
        return results;
    }

    // 2. Sort boxes (top to bottom, left to right)
    dt_boxes = sorted_boxes( dt_boxes );
    OCR_LOG_TRACE( "ocr", "TextSystem: boxes sorted (top-to-bottom, left-to-right)" );

    // 3. Crop text regions
    std::vector<cv::Mat> img_crop_list;
    img_crop_list.reserve( dt_boxes.size() );
    for ( const auto &box : dt_boxes ) {
        cv::Mat crop = get_rotate_crop_image( img, box );
        if ( !crop.empty() ) {
            img_crop_list.push_back( crop );
        }
    }

    if ( img_crop_list.empty() ) {
        OCR_LOG_DEBUG( "ocr", "TextSystem: all cropped regions empty, returning empty" );
        return results;
    }

    OCR_LOG_DEBUG( "ocr", "TextSystem: cropped %d text regions (from %d boxes)",
                   static_cast<int>( img_crop_list.size() ), static_cast<int>( dt_boxes.size() ) );

    // 4. Angle classification (optional)
    if ( use_rapid_orientation_ && orientation_classifier_ ) {
        auto cls_res = orientation_classifier_->classify( img_crop_list );
        int rotated_count = 0;
        for ( const auto &c : cls_res )
            if ( c.label != "0" ) ++rotated_count;
        OCR_LOG_DEBUG( "ocr", "TextSystem: orientation classified %d regions, %d rotated",
                       static_cast<int>( cls_res.size() ), rotated_count );
    } else if ( use_angle_cls_ && classifier_ ) {
        auto cls_res = classifier_->classify( img_crop_list );
        int rotated_count = 0;
        for ( const auto &c : cls_res )
            if ( c.label == "180" ) ++rotated_count;
        OCR_LOG_DEBUG( "ocr", "TextSystem: angle classified %d regions, %d rotated 180",
                       static_cast<int>( cls_res.size() ), rotated_count );
    }

    // 5. Text recognition
    auto rec_res = recognizer_->recognize( img_crop_list );
    OCR_LOG_DEBUG( "ocr", "TextSystem: recognized %d regions", static_cast<int>( rec_res.size() ) );

    // 6. Filter by drop_score and build results
    int dropped = 0;
    for ( size_t i = 0; i < dt_boxes.size() && i < rec_res.size(); ++i ) {
        if ( rec_res[i].score >= drop_score_ ) {
            Result r;
            r.box = dt_boxes[i];
            r.text = rec_res[i].text;
            r.score = rec_res[i].score;
            results.push_back( std::move( r ) );
        } else {
            ++dropped;
        }
    }

    OCR_LOG_DEBUG( "ocr", "TextSystem: %d results after drop_score filter (threshold=%.2f, dropped=%d)",
                   static_cast<int>( results.size() ), drop_score_, dropped );

    return results;
}

} // namespace ocr