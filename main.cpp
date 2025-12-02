# include <opencv.hpp>
#include <opencv2/cudaimgproc.hpp>
# include <iostream>
# include <time.h>
#include <thread>
#include <fstream>
#include <string>
#include <vector> 
#include <algorithm>
#include <numeric>
#include <filesystem>
#include <io.h>
#include <direct.h>
#include <opencv2/opencv.hpp>
#include <corecrt_io.h>




void CreateMultiLevelDirectory(const char* strFilePathName)
{
	char strFilePath[260];
	char* s, * p;

	strcpy_s(strFilePath, strFilePathName);

	s = strFilePath;

	do
	{
		p = strchr(s, '\\');
		if (p == NULL)
		{
			p = strchr(s, '//');
		}
		if (p)
		{
			*p = '\0';
		}
		s = strFilePath;

		// directory doesn't exist
		if (-1 == _access(s, 0))
		{
			// failed to create directory.
			if (-1 == _mkdir(s))
			{
				;
			}
		}

		if (p)
		{
			*p = '\\';
			s = p + 1;
		}
	} while (p);
}


bool GetFileNameInFolder(const std::string& sPath, std::vector<std::string>& vFile, const std::string& sType, bool bWithPath = false) {


	if (sPath.size() < 1 || sType.size() < 1)
		return false;

	vFile.clear();

	struct _finddata_t c_file;
	intptr_t hFile;

	std::string Target = sPath + "*" + sType;
	if ((hFile = _findfirst(Target.c_str()/*"*.c"*/, &c_file)) == -1L) {
		return false;
	}
	else {
		do {
			if (bWithPath)
				vFile.push_back(sPath + c_file.name);
			else
				vFile.push_back(c_file.name);
		} while (_findnext(hFile, &c_file) == 0);
		_findclose(hFile);
	}

	return int(vFile.size()) > 0;
}




void CPUTemplateMatch(cv::Mat img, cv::Mat templ, double& threshold, std::vector<cv::Rect>& finalBoxes, 
	std::vector<float>& confs, bool nonMaxSuppression = true, int minDist = 10)
{
	finalBoxes.clear();
	confs.clear();
	cv::Mat result;
	// 1. 执行模板匹配
	cv::matchTemplate(img, templ, result, cv::TM_CCOEFF_NORMED);

	// 2. 找到所有高于阈值的位置
	std::vector<cv::Point> locations;
	findNonZero(result >= threshold, locations);

	// 3. 应用非极大值抑制(NMS)去除重叠区域
	std::vector<cv::Rect> boxes;
	std::vector<float> scores;

	for (const auto& pt : locations) {
		boxes.emplace_back(pt.x, pt.y, templ.cols, templ.rows);
		scores.push_back(result.at<float>(pt));
	}

	std::vector<int> indices;
	if (nonMaxSuppression) {
		// 使用OpenCV的NMSBoxes函数
		cv::dnn::NMSBoxes(boxes, scores, threshold, 0.4f, indices);
	}
	else {
		// 不使用NMS，保留所有结果
		for (int i = 0; i < boxes.size(); ++i) {
			indices.push_back(i);
		}
	}

	// 4. 收集最终结果	
	for (int idx : indices) {
		finalBoxes.push_back(boxes[idx]);
		confs.push_back(scores[idx]);
		//cv::Rect roi_rect = boxes[idx];
		//cv::Mat roi = img(roi_rect);
		
		/*double feat_score, sim_score;
		feature_filter(templ,roi,feat_score);
		shape_filter(templ, roi, sim_score);*/
		//if (scores[idx] > 0.3)
			//std::cout << "good_matches=" << good_ransac << " , good_min=" << good_min << " , ncc_score=" << scores[idx] << " , sim_score=" << sim_score  << std::endl;
		
	}
	/*std::cout << indices.size() << std::endl;*/
}


void GPUTemplateMatch(cv::Mat img, cv::Mat templ, double& threshold, std::vector<cv::Rect>& finalBoxes,
	std::vector<float>& confs, bool nonMaxSuppression = true, int minDist = 10)
{
	finalBoxes.clear();
	confs.clear();

	// 上传图像到GPU
	cv::cuda::GpuMat gpu_img, gpu_templ, gpu_result;
	gpu_img.upload(img);
	gpu_templ.upload(templ);

	// 1. 在GPU上执行模板匹配
	cv::Ptr<cv::cuda::TemplateMatching> alg;
	alg = cv::cuda::createTemplateMatching(img.type(), cv::TM_CCOEFF_NORMED);
	alg->match(gpu_img, gpu_templ, gpu_result);
	
	// 下载结果回CPU
	cv::Mat result;
	gpu_result.download(result);

	// 2. 找到所有高于阈值的位置
	std::vector<cv::Point> locations;
	cv::findNonZero(result >= threshold, locations);

	// 3. 准备边界框和分数
	std::vector<cv::Rect> boxes;
	std::vector<float> scores;

	for (const auto& pt : locations) {
		boxes.emplace_back(pt.x, pt.y, templ.cols, templ.rows);
		scores.push_back(result.at<float>(pt));
	}

	// 4. 应用非极大值抑制
	std::vector<int> indices;
	if (nonMaxSuppression && !boxes.empty()) {
		cv::dnn::NMSBoxes(boxes, scores, threshold, 0.4f, indices);
	}
	else {
		// 不使用NMS，保留所有结果
		for (int i = 0; i < boxes.size(); ++i) {
			indices.push_back(i);
		}
	}

	// 5. 收集最终结果
	for (int idx : indices) {
		finalBoxes.push_back(boxes[idx]);
		confs.push_back(scores[idx]);
	}
}

 
cv::Mat computeLBP(const cv::Mat& src) {
	cv::Mat dst = cv::Mat::zeros(src.rows - 2, src.cols - 2, CV_8UC1);

	for (int i = 1; i < src.rows - 1; i++) {
		for (int j = 1; j < src.cols - 1; j++) {
			uchar center = src.at<uchar>(i, j);
			unsigned char lbp = 0;

			// 8邻域比较
			lbp |= (src.at<uchar>(i - 1, j - 1) > center) << 7;
			lbp |= (src.at<uchar>(i - 1, j) > center) << 6;
			lbp |= (src.at<uchar>(i - 1, j + 1) > center) << 5;
			lbp |= (src.at<uchar>(i, j + 1) > center) << 4;
			lbp |= (src.at<uchar>(i + 1, j + 1) > center) << 3;
			lbp |= (src.at<uchar>(i + 1, j) > center) << 2;
			lbp |= (src.at<uchar>(i + 1, j - 1) > center) << 1;
			lbp |= (src.at<uchar>(i, j - 1) > center) << 0;

			dst.at<uchar>(i - 1, j - 1) = lbp;
		}
	}
	return dst;
}

// 计算LBP直方图特征
std::vector<float> computeLBPHistogram(const cv::Mat& lbp_image, int bins = 256) {
	std::vector<float> histogram(bins, 0.0f);
	int total_pixels = lbp_image.rows * lbp_image.cols;

	for (int i = 0; i < lbp_image.rows; i++) {
		for (int j = 0; j < lbp_image.cols; j++) {
			int bin = lbp_image.at<uchar>(i, j);
			if (bin < bins) {
				histogram[bin] += 1.0f;
			}
		}
	}

	// 归一化
	for (int i = 0; i < bins; i++) {
		histogram[i] /= total_pixels;
	}

	return histogram;
};


std::vector<float> computeBlockNormalization(
	const std::vector<std::vector<float>>& cell_histograms,
	int cells_x, int cells_y,int block_size, int bins)
{

	std::vector<float> features;

	for (int by = 0; by <= cells_y - block_size; by++) {
		for (int bx = 0; bx <= cells_x - block_size; bx++) {
			// 提取block内的所有cell直方图
			std::vector<float> block_features;
			float block_norm = 0.0f;

			for (int y = 0; y < block_size; y++) {
				for (int x = 0; x < block_size; x++) {
					int cell_index = (bx + x) * bins;
					for (int b = 0; b < bins; b++) {
						float value = cell_histograms[by + y][cell_index + b];
						block_features.push_back(value);
						block_norm += value * value;
					}
				}
			}

			// L2归一化
			block_norm = std::sqrt(block_norm + 1e-6f);
			for (float& value : block_features) {
				value /= block_norm;
				features.push_back(value);
			}
		}
	}

	return features;

};
std::vector<float> computeHOGFeatures(const cv::Mat& mag, const cv::Mat& angle)
{	
	int cell_size = 8;
	int block_size = 2;
	int bins = 9;
	int cells_x = mag.cols / cell_size;
	int cells_y = mag.rows / cell_size;

	// 计算每个cell的直方图
	std::vector<std::vector<float>> cell_histograms(cells_y,
		std::vector<float>(cells_x * bins, 0.0f));

	for (int cy = 0; cy < cells_y; cy++) {
		for (int cx = 0; cx < cells_x; cx++) {
			int start_x = cx * cell_size;
			int start_y = cy * cell_size;

			for (int y = 0; y < cell_size; y++) {
				for (int x = 0; x < cell_size; x++) {
					int px = start_x + x;
					int py = start_y + y;

					if (px < mag.cols && py < mag.rows) {
						float magnitude = mag.at<float>(py, px);
						float direction = angle.at<float>(py, px);

						// 将方向映射到bin
						int bin = static_cast<int>((direction / 180.0f) * bins) % bins;
						cell_histograms[cy][cx * bins + bin] += magnitude;
					}
				}
			}
		}
	}

	// 块归一化
	return computeBlockNormalization(cell_histograms, cells_x, cells_y, block_size,bins);
}

std::vector<float> computeHOG(const cv::Mat& image) {
	cv::Mat gray;
	if (image.channels() > 1) {
		cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
	}
	else {
		gray = image.clone();
	}

	// 计算梯度
	cv::Mat gx, gy;
	cv::Sobel(gray, gx, CV_32F, 1, 0);
	cv::Sobel(gray, gy, CV_32F, 0, 1);

	// 计算梯度幅值和方向
	cv::Mat mag, angle;
	cv::cartToPolar(gx, gy, mag, angle, true); // angle in degrees

	return computeHOGFeatures(mag, angle);
}

float CosineSimilarity(const std::vector<float>& emb1,
	const std::vector<float>& emb2) {
	if (emb1.size() != emb2.size()) {
		std::cerr << "Vectors must be of the same size." << std::endl;
		return -1; // 或者抛出异常，取决于你的错误处理策略
	}
	float dot = 0.0;
	float emb1_sum = 0.0;
	float emb2_sum = 0.0;
	for (size_t i = 0; i < emb1.size(); i++) {
		dot += emb1[i] * emb2[i];
		emb1_sum += emb1[i] * emb1[i];
		emb2_sum += emb2[i] * emb2[i];
	}
	float d1 = std::sqrt(emb1_sum) * std::sqrt(emb2_sum);
	float d2 = std::numeric_limits<float>::epsilon();
	float d = (d1 < d2) ? d2 : d1;
	dot /= d;

	/*dot /= std::max(std::sqrt(emb1_sum) * std::sqrt(emb2_sum),
		std::numeric_limits<float>::epsilon());*/

	return dot;
}

float InnerCosine(const std::vector<float>& emb1,
	const std::vector<float>& emb2) {
	if (emb1.size() != emb2.size()) {
		std::cerr << "Vectors must be of the same size." << std::endl;
		return -1; // 或者抛出异常，取决于你的错误处理策略
	}
	float dot = std::inner_product(emb1.begin(), emb1.end(), emb2.begin(), 0.0);
	float emb1_sum = std::inner_product(emb1.begin(), emb1.end(), emb1.begin(), 0.0);
	float emb2_sum = std::inner_product(emb2.begin(), emb2.end(), emb2.begin(), 0.0);

	float d1 = std::sqrt(emb1_sum) * std::sqrt(emb2_sum);
	float d2 = std::numeric_limits<float>::epsilon();
	float d = (d1 < d2) ? d2 : d1;
	dot /= d;

	/*dot /= std::max(std::sqrt(emb1_sum) * std::sqrt(emb2_sum),
		std::numeric_limits<float>::epsilon());*/
	return dot;
}


void feature_lbp_hog(const cv::Mat& temp_im, const cv::Mat& pred_roi,
	double& score)
{	
	//cv::resize(temp_im, temp_im, cv::Size(128, 128));
	//cv::resize(pred_roi, pred_roi, cv::Size(128, 128));
	// 提取LBP特征与HOG特征
	cv::Mat temp_lbp = computeLBP(temp_im);
	std::vector<float> temp_lbp_histogram = computeLBPHistogram(temp_lbp);
	std::vector<float> temp_hog_features = computeHOG(temp_im);

	cv::Mat pred_lbp = computeLBP(pred_roi);
	std::vector<float> pred_lbp_histogram = computeLBPHistogram(pred_lbp);
	std::vector<float> pred_hog_features = computeHOG(temp_im);

	// 组合特征
	std::vector<float> combined_feat1, combined_feat2;
	combined_feat1.insert(combined_feat1.end(),
		temp_lbp_histogram.begin(), temp_lbp_histogram.end());
	combined_feat1.insert(combined_feat1.end(),
		temp_hog_features.begin(), temp_hog_features.end());

	combined_feat2.insert(combined_feat2.end(),
		pred_lbp_histogram.begin(), pred_lbp_histogram.end());
	combined_feat2.insert(combined_feat2.end(),
		pred_hog_features.begin(), pred_hog_features.end());

	score = CosineSimilarity(combined_feat1, combined_feat2);
	double incs = InnerCosine(combined_feat1, combined_feat2);
	//std::cout << "cosine : " << score << "   " << incs << std::endl;

}

void sortContoursByArea(std::vector<std::vector<cv::Point>>& contours, bool descending = true) {
	// 计算每个轮廓的面积并存储为(面积, 索引)对
	std::vector<std::pair<double, int>> area_index_pairs;

	for (int i = 0; i < contours.size(); i++) {
		double area = cv::contourArea(contours[i]);
		area_index_pairs.push_back(std::make_pair(area, i));
	}

	// 根据面积排序
	if (descending) {
		// 降序排列
		std::sort(area_index_pairs.begin(), area_index_pairs.end(),
			[](const std::pair<double, int>& a, const std::pair<double, int>& b) {
				return a.first > b.first;
			});
	}
	else {
		// 升序排列
		std::sort(area_index_pairs.begin(), area_index_pairs.end(),
			[](const std::pair<double, int>& a, const std::pair<double, int>& b) {
				return a.first < b.first;
			});
	}

	// 重新排列轮廓向量
	std::vector<std::vector<cv::Point>> sorted_contours;
	for (const auto& pair : area_index_pairs) {
		sorted_contours.push_back(contours[pair.second]);
	}

	// 用排序后的轮廓替换原轮廓
	contours = sorted_contours;
}

void shape_filter(const cv::Mat& temp_im, const cv::Mat& pred_roi,
	double& ave_similarity)
{
	//cv::threshold(pred_roi, pred_roi, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
	//cv::threshold(temp_im, temp_im, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);

	// 使用自适应阈值，类似Halcon的自动阈值处理
	/*adaptiveThreshold(pred_roi, pred_roi, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
		cv::THRESH_BINARY_INV, 11, 2);
	adaptiveThreshold(temp_im, temp_im, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
		cv::THRESH_BINARY_INV, 11, 2);*/

	cv::GaussianBlur(temp_im, temp_im, cv::Size(5, 5), 4, 4);
	cv::GaussianBlur(pred_roi, pred_roi, cv::Size(5, 5), 4, 4);

	//cv::Mat canny;	// 去噪声与二值化
	Canny(temp_im, temp_im, 40, 255, 3, false);//？3是sobel直径 不能改动
	Canny(pred_roi, pred_roi, 40, 255, 3, false);//？3是sobel直径 不能改动
	//膨胀运算，将细小缝隙填补上
	cv::Mat kernel = cv::getStructuringElement(0, cv::Size(6, 5));
	cv::dilate(temp_im, temp_im, kernel);
	cv::dilate(pred_roi, pred_roi, kernel);

	/*cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
	morphologyEx(pred_roi, pred_roi, cv::MORPH_CLOSE, kernel);
	morphologyEx(temp_im, temp_im, cv::MORPH_CLOSE, kernel);*/

	// 检测轮廓
	std::vector<std::vector<cv::Point>> tmp_contours, prd_contours;
	cv::findContours(pred_roi, prd_contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
	cv::findContours(temp_im, tmp_contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

	sortContoursByArea(tmp_contours, true);
	sortContoursByArea(prd_contours, true);
	int tc_num = tmp_contours.size();
	int pc_num = prd_contours.size();

	// 计算与数据库中所有形状的相似度
	double all_similarity_sum = 0.0;
	if (tc_num  >=1 )
	{
		for (size_t i = 0; i < 2; i++) {
			// 简化轮廓点，保持形状特征
			double min_similarity = 1.0;
			for (size_t j = 0; j < prd_contours.size(); j++)
			{
				std::vector<cv::Point> tmp_approx, prd_approx;
				double tmp_epsilon = 0.0008 * cv::arcLength(tmp_contours[i], true);
				approxPolyDP(tmp_contours[i], tmp_approx, tmp_epsilon, true);
				double prd_epsilon = 0.0008 * cv::arcLength(prd_contours[j], true);
				approxPolyDP(prd_contours[j], prd_approx, prd_epsilon, true);

				double similarity = cv::matchShapes(tmp_approx, prd_approx, cv::CONTOURS_MATCH_I3, 0.0);
				//similarity_v.push_back(similarity);
				min_similarity = (similarity < min_similarity) ? similarity : min_similarity;
			}
			all_similarity_sum += min_similarity;

		}

	}

	
	
	//double sum = std::accumulate(all_similarity.begin(), all_similarity.end(), 0.0); // 使用accumulate来累加所有元素
	ave_similarity = all_similarity_sum / tmp_contours.size(); // 计算平均值


	// 选择轮廓
	//cv::Mat contour1 = cv::Mat(contours1[0]);
	//cv::Mat contour2 = cv::Mat(contours2[0]);

	//// 计算形状匹配值
	//double matchValue = cv::matchShapes(contour1, contour2, cv::CONTOURS_MATCH_I1, 0);
	//similarity = cv::matchShapes(tmp_contours[0], prd_contours[0], cv::CONTOURS_MATCH_I3, 0.0);
	//std::cout << "形状匹配值: " << ave_similarity << "  , all_similarity_sum " << all_similarity_sum <<std::endl;

}


//vector<KeyPoint> keypoints_1, keypoints_2; //remember to clear in loop
//vector <KeyPoint> RR_KP1, RR_KP2;
//Mat dstImage1, dstImage2;
//
//vector<DMatch> rough_match(vector<DMatch>& match1) {
//	vector<DMatch> match2;
//	double min_dist = 1000, max_dist = 0;
//	for (int i = 0; i < dstImage1.rows; i++)
//	{
//		double dist = match1[i].distance;
//		if (dist < min_dist) min_dist = dist;
//		if (dist > max_dist) max_dist = dist;
//	}
//	//cout << "Max_dist=" << max_dist << endl;
//	//cout << "Min_dist=" << min_dist << endl;
//	for (int i = 0; i < dstImage1.rows; i++)
//	{
//		if (match1[i].distance <= max(2 * min_dist, 3.0))//you can change this parameter
//		{
//			match2.push_back(match1[i]);
//		}
//	}
//	return match2;
//}
//


//vector<DMatch> ransac(vector<DMatch>& match3) {
//	vector<DMatch> m_Matches(match3);
//	vector <KeyPoint> RAN_KP1, RAN_KP2;
//	for (size_t i = 0; i < match3.size(); i++) {
//		RAN_KP1.push_back(keypoints_1[match3[i].queryIdx]);
//		RAN_KP2.push_back(keypoints_2[match3[i].trainIdx]);
//	}
//	vector <Point2f> p01, p02;
//	KeyPoint::convert(RAN_KP1, p01);
//	KeyPoint::convert(RAN_KP2, p02);
//	vector<uchar> RansacStatus;
//	Mat Fundamental = findFundamentalMat(p01, p02, RansacStatus, FM_RANSAC);
//	//Mat Fundamental = cvFindFundamentalMat(p01, p02, RansacStatus, CV_FM_RANSAC);
//	int index = 0;
//	vector<DMatch> match4;
//	for (size_t i = 0; i < match3.size(); i++) {
//		if (RansacStatus[i] != 0) {
//			RR_KP1.push_back(RAN_KP1[i]);
//			RR_KP2.push_back(RAN_KP2[i]);
//			m_Matches[i].queryIdx = index;
//			m_Matches[i].trainIdx = index;
//			match4.push_back(m_Matches[i]);
//			index++;
//		}
//	}
//	return match4;
//}
//

//void featurepoints_filter(const cv::Mat& img_1, const cv::Mat& img_2,
//	double& ave_similarity)
//{	
//	Feature_compare tmp(ORB_, BF_);//if use SURF/SIFT BF,you need GPU supported
//
//	
//	if (tmp.feature_type == 0 || tmp.feature_type == 1) {
//		tmp.normal_detector->detect(img_1, keypoints_1);
//		tmp.normal_detector->detect(img_2, keypoints_2);
//		tmp.descriptor->compute(img_1, keypoints_1, dstImage1);
//		tmp.descriptor->compute(img_2, keypoints_2, dstImage2);
//	}
//	if (tmp.feature_type == 2 || tmp.feature_type == 3) {
//		tmp.extra_detector->detectAndCompute(img_1, Mat(), keypoints_1, dstImage1);
//		tmp.extra_detector->detectAndCompute(img_2, Mat(), keypoints_2, dstImage2);
//	}
//	if (tmp.match_type == FL_) {
//		dstImage1.convertTo(dstImage1, CV_32F);
//		dstImage2.convertTo(dstImage2, CV_32F);
//	}
//	vector<DMatch> matches;
//	tmp.matcher->match(dstImage1, dstImage2, matches, Mat());
//	vector<DMatch> good_matches = rough_match(matches);
//	int ptCount = good_matches.size();
//	if (ptCount <= 5)
//	{
//	    cout << "Don't find enough match points" << endl;
//		//continue;
//  
//	}
//	else
//	{
//		vector<DMatch> RR_matches = ransac(good_matches);
//		cout << "RR_matches.size:" << RR_matches.size() << endl;
//	}
//
//
//}

//#define brisk
//#define surf
//#define freak
//#define harris
//#define sift
//#define orb
void featurepoints_match(const cv::Mat& img1, const cv::Mat& img2,
	double& ave_similarity)
{	
#ifdef orb
	Ptr<BRISK> orbFeat = BRISK::create(40, 3, 1.f);
	Ptr<ORB> orbFeat = ORB::create(40000, 1.2f, 2, 31, 0, 2, ORB::FAST_SCORE);
	//Ptr<ORB> orbFeat = ORB::create(20000, 1.2f, 6, 31, 0, 2, ORB::HARRIS_SCORE);

	vector<KeyPoint> keypoint1;
	vector<KeyPoint> keypoint2;

	Mat descrip1, descrip2;
	orbFeat->detectAndCompute(img1, Mat(), keypoint1, descrip1);
	orbFeat->detectAndCompute(img2, Mat(), keypoint2, descrip2);
	// 最近邻点和次近邻点匹配
	BFMatcher matcher2(NORM_HAMMING);
	Ptr<FlannBasedMatcher> matcher3 = makePtr<FlannBasedMatcher>(makePtr<flann::LshIndexParams>(12, 20, 1));
	vector<vector<DMatch>> matches_nn;
	vector<DMatch> goodMatches_nn;
	const float ratio = 0.7;
	matcher3->knnMatch(descrip1, descrip2, matches_nn, 2);
	for (int i = 0; i < matches_nn.size() && matches_nn[i].size() == 2; i++)
	{
		DMatch& bestMatch = matches_nn[i][0];
		DMatch& betterMatch = matches_nn[i][1];
		if (bestMatch.distance < ratio * betterMatch.distance)
		{
			goodMatches_nn.push_back(bestMatch);
		}

	}
	std::cout << "goodMatches_nn " << goodMatches_nn.size() << endl;
#endif //  ORB

#ifdef brisk
	Ptr<BRISK> orbFeat = BRISK::create(40, 3, 1.f);

	vector<KeyPoint> keypoint1;
	vector<KeyPoint> keypoint2;

	Mat descrip1, descrip2;
	clock_t start_detec = time(NULL);
	orbFeat->detectAndCompute(img1, Mat(), keypoint1, descrip1);
	clock_t end_detec = time(NULL);
	//cout << "detect cost time is: " << end_detec - start_detec << endl;
	orbFeat->detectAndCompute(img2, Mat(), keypoint2, descrip2);
	// 最近邻点和次近邻点匹配
	Ptr<DescriptorMatcher> matrcher2 = DescriptorMatcher::create("BruteForce-Hamming");
	vector<vector<DMatch>> matches_nn;
	vector<DMatch> goodMatches_nn;
	const float ratio = 0.7;
	matrcher2->knnMatch(descrip1, descrip2, matches_nn, 2);
	for (int i = 0; i < matches_nn.size(); i++)
	{
		DMatch& bestMatch = matches_nn[i][0];
		DMatch& betterMatch = matches_nn[i][1];
		if (bestMatch.distance < ratio * betterMatch.distance)
		{
			goodMatches_nn.push_back(bestMatch);
		}
	}
	std::cout << "goodMatches_nn " << goodMatches_nn.size() << endl;
#endif
#ifdef surf
	Ptr<SURF> orbFeat = SURF::create(400);

	vector<KeyPoint> keypoint1;
	vector<KeyPoint> keypoint2;

	Mat descrip1, descrip2;
	clock_t start_detec = time(NULL);
	orbFeat->detectAndCompute(img1, Mat(), keypoint1, descrip1);
	clock_t end_detec = time(NULL);
	std::cout << "detect cost time is: " << end_detec - start_detec << endl;
	orbFeat->detectAndCompute(img2, Mat(), keypoint2, descrip2);
	std:cout << "descriptors type is" << descrip2.type() << endl;


	clock_t start = time(NULL);
	// 最近邻点和次近邻点匹配
	Ptr<DescriptorMatcher> matrcher2 = DescriptorMatcher::create("FlannBased");
	vector<vector<DMatch>> matches_nn;
	vector<DMatch> goodMatches_nn;
	const float ratio = 0.7;
	matrcher2->knnMatch(descrip1, descrip2, matches_nn, 2);
	//#pragma omp parallel for
	for (int i = 0; i < matches_nn.size(); i++)
	{
		DMatch& bestMatch = matches_nn[i][0];
		DMatch& betterMatch = matches_nn[i][1];
		if (bestMatch.distance < ratio * betterMatch.distance)
		{
			goodMatches_nn.push_back(bestMatch);
		}
	}
	std::cout << "goodMatches_nn " << goodMatches_nn.size() << endl;
#endif
#ifdef freak
	Ptr<FREAK> orbFeat = FREAK::create();

	vector<KeyPoint> keypoint1;
	vector<KeyPoint> keypoint2;

	Mat descrip1, descrip2;
	clock_t start_detec = time(NULL);
	orbFeat->detectAndCompute(img1, Mat(), keypoint1, descrip1);
	clock_t end_detec = time(NULL);
	std::cout << "detect cost time is: " << end_detec - start_detec << endl;
	orbFeat->detectAndCompute(img2, Mat(), keypoint2, descrip2);
	std:cout << "descriptors type is" << descrip2.type() << endl;


	clock_t start = time(NULL);
	// 最近邻点和次近邻点匹配
	Ptr<DescriptorMatcher> matrcher2 = DescriptorMatcher::create("BruteForce-Hamming");
	vector<vector<DMatch>> matches_nn;
	vector<DMatch> goodMatches_nn;
	const float ratio = 0.7;
	matrcher2->knnMatch(descrip1, descrip2, matches_nn, 2);
	//#pragma omp parallel for
	for (int i = 0; i < matches_nn.size(); i++)
	{
		DMatch& bestMatch = matches_nn[i][0];
		DMatch& betterMatch = matches_nn[i][1];
		if (bestMatch.distance < ratio * betterMatch.distance)
		{
			goodMatches_nn.push_back(bestMatch);
		}
	}
	std::cout << "goodMatches_nn " << goodMatches_nn.size() << endl;
#endif
#ifdef harris
	
	Mat harrisCorner1, harrisCorner2;

	clock_t start = time(NULL);
	cv::cornerHarris(img1, harrisCorner1, 2, 3, 0.04);
	cv::cornerHarris(img2, harrisCorner2, 2, 3, 0.04);

	Mat dst_norm1, dst_norm2;
	normalize(harrisCorner1, dst_norm1, 0, 255, NORM_MINMAX, CV_32FC1, Mat());
	normalize(harrisCorner1, dst_norm2, 0, 255, NORM_MINMAX, CV_32FC1, Mat());

	vector<KeyPoint> keypoints1, keypoints2;
	for (int i = 0; i < dst_norm1.rows; i++)
	{
		for (int j = 0; j < dst_norm1.cols; j++)
		{
			if ((int)dst_norm1.at<float>(i, j) > 70)
			{
				KeyPoint keypoint1;
				keypoint1.pt.x = j;
				keypoint1.pt.y = i;
				keypoints1.push_back(keypoint1);
			}
			if ((int)dst_norm2.at<float>(i, j) > 70)
			{
				KeyPoint keypoint2;
				keypoint2.pt.x = j;
				keypoint2.pt.y = i;
				keypoints2.push_back(keypoint2);
			}
		}
	}
	Mat descrip1, descrip2;
	Ptr<BRISK> surfDet = BRISK::create();
	surfDet->compute(img1, keypoints1, descrip1);
	surfDet->compute(img2, keypoints2, descrip2);
	clock_t end = time(NULL);
	cout << "detect cost time is: " << end - start << endl;
	//	// 最近邻点和次近邻点匹配
	Ptr<DescriptorMatcher> matrcher2 = DescriptorMatcher::create("BruteForce-Hamming");
	vector<vector<DMatch>> matches_nn;
	vector<DMatch> goodMatches_nn;
	const float ratio = 0.7;
	matrcher2->knnMatch(descrip1, descrip2, matches_nn, 2);
	//#pragma omp parallel for
	for (int i = 0; i < matches_nn.size(); i++)
	{
		DMatch& bestMatch = matches_nn[i][0];
		DMatch& betterMatch = matches_nn[i][1];
		if (bestMatch.distance < ratio * betterMatch.distance)
		{
			goodMatches_nn.push_back(bestMatch);
		}
	}
	std::cout << "goodMatches_nn " << goodMatches_nn.size() << endl;
#endif

#ifdef sift
	Ptr<SIFT> orbFeat = SIFT::create(20000);

	vector<KeyPoint> keypoint1;
	vector<KeyPoint> keypoint2;

	Mat descrip1, descrip2;
	clock_t start_detec = time(NULL);
	orbFeat->detectAndCompute(img1, Mat(), keypoint1, descrip1);
	clock_t end_detec = time(NULL);
	std::cout << "detect cost time is: " << end_detec - start_detec << endl;
	orbFeat->detectAndCompute(img2, Mat(), keypoint2, descrip2);
std:cout << "descriptors type is" << descrip2.type() << endl;


	clock_t start = time(NULL);
	// 最近邻点和次近邻点匹配
	Ptr<DescriptorMatcher> matrcher2 = DescriptorMatcher::create("FlannBased");
	vector<vector<DMatch>> matches_nn;
	vector<DMatch> goodMatches_nn;
	const float ratio = 0.7;
	matrcher2->knnMatch(descrip1, descrip2, matches_nn, 2);
	//#pragma omp parallel for
	for (int i = 0; i < matches_nn.size(); i++)
	{
		DMatch& bestMatch = matches_nn[i][0];
		DMatch& betterMatch = matches_nn[i][1];
		if (bestMatch.distance < ratio * betterMatch.distance)
		{
			goodMatches_nn.push_back(bestMatch);
		}
	}
	std::cout << "goodMatches_nn " << goodMatches_nn.size() << endl;
#endif

}

//void track_detect(cv::Mat x, cv::Mat z, double& threshold, std::vector<cv::Rect>& finalBoxes,
//	std::vector<float>& confs, bool nonMaxSuppression = true, int minDist = 10)
//{
//	using namespace FFTTools;
//	std::shared_ptr<KCFTracker> kcf_tracker = std::make_shared<KCFTracker>(true, false, true, false);
//	//cv::Mat k = kcf_tracker->gaussianCorrelation(x, z);
//	//cv::Mat res = (real(fftd(complexMultiplication(_alphaf, fftd(k)), true)));
//
//
//}



int main(int argc, char** argv)
{	

	std::string data_root = "E:\\Fab_Lib\\PSL_ADC\\match_gpu _cpu\\18845_important\\";
	std::string outputs = "bmatch_18845_important_results_0.35";
	CreateMultiLevelDirectory(outputs.c_str());
	cv::Mat templateImage = cv::imread("E:\\Fab_Lib\\PSL_ADC\\ShapeMatch\\ShapeMatch\\m\\rotated_template_90deg.bmp", 0);
	std::vector<cv::String> file_names;
	GetFileNameInFolder(data_root, file_names, ".bmp");
	for (int i = 0; i < file_names.size(); i++)
	{	
		auto split_start = std::chrono::steady_clock::now();
		std::string big_imgpath = data_root + file_names[i];
		cv::Mat testImage = cv::imread(big_imgpath, 0);

		//if (templateImage.empty() || testImage.empty())
		//{
		//	std::cerr << "无法读取图像文件!" << std::endl;
		//	return -1;
		//}

		//// 检查图像尺寸
		//std::cout << "测试图像尺寸: " << testImage.cols << " x " << testImage.rows << std::endl;
		//std::cout << "模板图像尺寸: " << templateImage.cols << " x " << templateImage.rows << std::endl;

		double Th = 0.35;
		//double Th = 0.62;
		//double Th = 0.65;

		cv::Mat srcCopy;
		cv::cvtColor(testImage, srcCopy, cv::COLOR_GRAY2BGR);
		std::vector<cv::Rect> match_boxes;
		std::vector<float> match_scores;
		CPUTemplateMatch(testImage, templateImage, Th, match_boxes, match_scores);
		//GPUTemplateMatch(testImage, templateImage, Th, match_boxes, match_scores);
		auto split_end = std::chrono::steady_clock::now();
		double split_spent_ms = std::chrono::duration<double, std::milli>(split_end - split_start).count();
		//	std::cout << "---------Split cost time:    " << split_spent_ms << "   ms " << std::endl;
		
		std::cout << file_names[i] << "  , matched num :  " << match_boxes.size() << "  , Split cost time :" << split_spent_ms << "   ms " << std::endl;
		for (int n = 0; n < (int)match_boxes.size(); n++) {
			cv::Mat pred_mat = testImage(match_boxes[n]);
			float ncc_score = match_scores[n];

			double contour_similarity, feat_score;
			//feature_lbp_hog(templateImage, pred_mat, feat_score);
			featurepoints_match(templateImage, pred_mat, feat_score);
			//shape_filter(templateImage, pred_mat, feat_score);
			if (feat_score  < 0.8)
			{
				//std::cout << "feat_score :   " << feat_score << std::endl;
				cv::rectangle(srcCopy, match_boxes[n], cv::Scalar(0, 255, 0), 2);
				int cx = match_boxes[n].x + match_boxes[n].width / 2;
				int cy = match_boxes[n].y + match_boxes[n].height / 2;
				cv::circle(srcCopy, cv::Point(cx, cy), 1, cv::Scalar(55, 250, 200), 1, 1);
				std::string text = std::to_string(match_scores[n]) + ", " + std::to_string(feat_score);
				//cv::putText(srcCopy, text, cv::Point(match_boxes[n].x - 2, match_boxes[n].y - 2), cv::FONT_HERSHEY_SCRIPT_SIMPLEX, 0.2, (255, 255, 255), 0.2);
				cv::putText(srcCopy, text, cv::Point(match_boxes[n].x - 2, match_boxes[n].y - 2),cv::FONT_HERSHEY_SCRIPT_SIMPLEX,0.2,(255, 255,255), 0.2);

			}
			
			
		}
		cv::imwrite(outputs + "\\" + file_names[i], srcCopy);

		}


	return 0;
}
