Project Overview
This project transforms raw YouTube data into actionable marketing intelligence. By analyzing video metadata and audience comments, the system predicts the success of influencer collaborations, helping brands reduce campaign costs while maximizing reach and engagement.

Core Objectives
Niche Identification: Pinpoint high-growth content categories for targeted marketing.

Sentiment Analysis: Extract deep audience insights from comment sections using state-of-the-art NLP.

Engagement Forecasting: Predict Engagement Rates and View counts to justify ROI before a campaign begins.

Key Features
Transformer-Based NLP: Utilizes BERT (Bidirectional Encoder Representations from Transformers) to extract semantic embeddings from video titles.

Advanced Sentiment Engine: Fine-tuned sentiment analysis to gauge audience reception beyond simple "likes."

Predictive Modeling: A hybrid pipeline feeding semantic features and metadata into an XGBoost regressor for accurate engagement forecasting.

Data-Driven Optimization: Identifies the correlation between content style and audience retention.

Technical Stack
Language: Python 3.9+

Deep Learning: PyTorch / HuggingFace Transformers (BERT)

Machine Learning: XGBoost, Scikit-learn

Data Processing: Pandas, NumPy

Visualization: Matplotlib, Seaborn

Datasets
The project utilizes two primary datasets for training and validation:

videos-stats.csv: Contains video metadata including titles, tags, view counts, and categories.

comments.csv: A collection of user comments for sentiment extraction and engagement mapping.

Installation
Clone the repository:

Bash
git clone https://github.com/ParthBhimani2712/YouTube-Influencer-Engagement.git
cd YouTube-Influencer-Engagement
Create a virtual environment:

Bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
Install dependencies:

Bash
pip install -r requirements.txt
Methodology
The project follows a modular AI pipeline:

Feature Extraction: Video titles are processed through a pre-trained BERT model to capture context and intent.

Sentiment Scoring: Audience comments are analyzed to generate a weighted sentiment score for each influencer.

Engine Fusion: Semantic features are concatenated with numerical metadata (subscriber count, upload frequency, etc.).

Prediction: The combined feature set is passed to an XGBoost model to predict the final Engagement Rate.

About the Author
Parth Bhimani
A B.Tech graduate from IIT Roorkee with a focus on Biosciences and Bioengineering. This project bridges the gap between biological data analysis methodologies and large-scale digital marketing AI, developed from experience in the influencer marketing industry at CollabKart.
