# InclusiveHAR -- Human Activity Recognition Using Machine Learning

## 1. Project Overview

InclusiveHAR is a machine learning-based Human Activity Recognition
(HAR) system that analyses smartphone sensor measurements to identify
different human physical activities. The project uses available motion
sensor measurements to develop and evaluate machine learning models.

The project investigates traditional machine learning and deep learning
approaches for activity classification. It also considers activity
recognition across participant groups, including participants with and
without disabilities, where the dataset provides the relevant
information.

A Flask-based web application allows users to upload CSV files
containing smartphone sensor measurements and obtain activity
predictions using the selected trained model.

## 2. Project Objectives

-   Investigate smartphone sensor data for human activity recognition.
-   Preprocess sensor measurements and extract meaningful features.
-   Develop and compare machine learning and deep learning models.
-   Evaluate model performance using appropriate classification metrics.
-   Investigate model performance across participant groups, where
    supported by the data.
-   Implement a Flask-based web application for activity prediction.
-   Validate the application using compatible test datasets.

## 3. Repository Structure

The repository is expected to contain the following main project
materials. Update this example if your actual extracted application has
a different structure.

``` text
InclusiveHAR-Project/
│
├── InclusiveHAR_Model_Training.ipynb
├── InclusiveHAR_multiactivity_test.csv
│
├── InclusiveHAR_Flask_App/
│   ├── app.py
│   ├── models/
│   │   ├── best_model.pkl
│   │   ├── traditional_feature_columns.pkl
│   │   └── model_metadata.json
│   ├── templates/
│   ├── static/
│   ├── requirements.txt
│   └── README.md
│
└── README.md
```

## 4. Technologies and Software Requirements

  -----------------------------------------------------------------------
  Technology                          Purpose
  ----------------------------------- -----------------------------------
  Python                              Programming language

  Google Colab                        Model development and
                                      experimentation

  Pandas                              Dataset manipulation

  NumPy                               Numerical computations

  Scikit-learn                        Machine learning and evaluation

  TensorFlow / Keras                  Deep learning, if used in the
                                      notebook

  XGBoost                             Gradient boosting, if used in the
                                      notebook

  Matplotlib and Seaborn              Data visualisation

  Flask                               Web application development

  Joblib / Pickle                     Saving and loading trained models

  HTML and CSS                        Web application interface

  Git and GitHub                      Version control and project
                                      repository
  -----------------------------------------------------------------------

**System requirements:** Windows,  a compatible Python
version; and sufficient memory for the dataset and model. Python 3.10 is
a suggested starting point, but use the version supported by the
project's actual dependencies.

## 5. Dataset Description

The repository includes the test dataset:

`InclusiveHAR_multiactivity_test.csv`

The training notebook also refers to `InclusiveHAR_dataset_v2.csv`. The
latter is not included in the uploaded project materials described here,
so obtain it from its authorised source before attempting to reproduce
the complete training process.

The dataset is intended for activity recognition using smartphone sensor
measurements. Check the notebook and CSV headers for the exact sensor
columns, participant fields and target-label name. Do not assume that
every dataset version contains the same columns.

## 6. Machine Learning Methodology

The project workflow may include the following stages, as implemented in
the training notebook:

1.  Load and explore the available dataset.
2.  Clean and preprocess sensor measurements.
3.  Select the sensor attributes required by the model.
4.  Prepare training and testing data.
5.  Segment sensor measurements into windows, if required by the
    implementation.
6.  Extract or prepare features.
7.  Train and compare the implemented machine learning models.
8.  Evaluate model performance using suitable metrics.
9.  Save the selected model and supporting metadata.
10. Integrate the saved model into the Flask application.

Refer to `InclusiveHAR_Model_Training.ipynb` for the actual implemented
procedures and model configurations.

## 7. Model Evaluation

Use the evaluation measures implemented in the notebook. Common
classification measures include:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   ROC-AUC, where applicable
-   Confusion matrix

Report the actual measured results from your experiments. Do not insert
example or expected scores as if they were achieved results.

## 8. Installation and Configuration

### Step 1: Clone the Repository

``` bash
git clone https://github.com/tekisrinivasamurari681
```

### Step 2: Navigate to the Flask Application

``` bash
cd InclusiveHAR-Project/InclusiveHAR_Flask_App
```

### Step 3: Create a Virtual Environment

``` bash
python -m venv venv
```

Activate it on Windows:

``` bash
venv\Scripts\activate
```

On macOS or Linux:

``` bash
source venv/bin/activate
```

### Step 4: Install Dependencies

``` bash
pip install -r requirements.txt
```

Ensure that the trained model files and supporting metadata are present
in the directories expected by the application. If the application uses
a different entry-point filename or model location, follow the actual
project configuration.

## 9. Running the Flask Application

From the Flask application directory, run the entry-point script. If the
entry point is `app.py`, use:

``` bash
python app.py
```

Open the local address shown in the terminal. A common Flask development
address is:

``` text
http://127.0.0.1:5000/
```

The application is intended to accept compatible CSV sensor data and
return activity predictions. The required CSV columns and upload
procedure should be confirmed against the application implementation.

## 10. Testing Instructions

Use `InclusiveHAR_multiactivity_test.csv` as a test input if it matches
the columns and format expected by the application.

1.  Install the dependencies.
2.  Start the Flask application.
3.  Open the application in a web browser.
4.  Navigate to the CSV upload section.
5.  Select a compatible test CSV file.
6.  Submit the file.
7.  Review the generated predictions and any validation messages.
8.  Record the test outcome and investigate errors.

The uploaded CSV must contain the columns and data format required by
the model. Include additional sample inputs or test accounts only if
they are needed by the actual application and are safe to share.

## 11. Known Limitations

-   Predictions depend on the quality and compatibility of uploaded
    sensor measurements.
-   The application is limited to the input format and activities
    supported by the trained model.
-   Model performance may vary across participants and activity
    categories.
-   Group-level performance analysis depends on the availability and
    representation of relevant participant information.
-   The application should be treated as a research and demonstration
    artefact, not as a medical diagnostic system.
-   Reproducing model training requires access to the original training
    dataset and compatible dependencies.

Update this section after testing so that it reflects the limitations
actually observed.

## 12. Third-Party Resources and Licensing

The project may use open-source Python libraries and frameworks,
including Pandas, NumPy, Scikit-learn, Flask, TensorFlow and XGBoost,
where included in the implementation. Follow the licence terms of each
dependency.

Record the original dataset provider, dataset URL and applicable licence
or usage conditions here before final submission. Do not redistribute
datasets, code or model artefacts unless the relevant permissions allow
it.

## 13. Project Development and Version Control

GitHub is used to maintain the project repository and document
development progress. Use meaningful commits when completing genuine
development activities, such as:

-   Adding the initial project structure.
-   Adding the dataset and preprocessing notebook.
-   Adding machine learning implementation.
-   Adding trained model artefacts.
-   Adding the Flask application.
-   Updating tests and documentation.

Identify the final assessed version using a GitHub release, tag or final
commit. Maintain the repository history throughout development.

## 14. Author and Module Information

**Project:** InclusiveHAR -- Human Activity Recognition Using Machine
Learning\
**Module:** 7005SCN -- Individual Research Project\
**Institution:** Coventry University Group\
**Repository:** Add the GitHub repository URL here.
