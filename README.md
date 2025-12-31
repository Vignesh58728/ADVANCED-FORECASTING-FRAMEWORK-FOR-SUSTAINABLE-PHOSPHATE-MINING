# Advanced Forecasting Framework for Sustainable Phosphate Mining

## Abstract
Adapting to an ever-changing environment is a critical challenge in phosphate mining. This project utilizes **Ridge Regression** to manage dynamic conditions effectively. The system provides a web-based interface for monitoring phosphate/sulfur levels and forecasting water usage versus production, incorporating **Continuous Learning** to adapt to new data over time.

## Data Analytics Model
-   **Algorithm:** Ridge Regression (L2 Regularization)
-   **Feature Engineering:** Polynomial Features (Degree 2)
-   **Optimization:** GridSearchCV for hyperparameter tuning.

## Features
-   **Role-Based Access Control:**
    -   **Admin:** Approve users, manage system.
    -   **Process Unit:** Access AI Forecasting tools.
    -   **Contractor/Provisioner:** Monitor resource levels.
-   **AI Forecasting:** Predict production based on water usage.
-   **Continuous Learning:** Feed real-time data to retrain the model instantly.
-   **Secure Authentication:** Secure login & registration flows.

## Tech Stack
-   **Backend:** Python, Flask
-   **Database:** SQLite, SQLAlchemy
-   **ML Core:** Scikit-Learn, Pandas, NumPy
-   **Frontend:** HTML5, Bootstrap 5

## Installation

1.  **Clone/Download the repository.**
2.  **Install Dependencies:**
    ```bash
    pip install flask flask-sqlalchemy flask-login pandas numpy scikit-learn matplotlib
    ```
3.  **Run the Application:**
    ```bash
    python app.py
    ```
4.  **Access the Dashboard:**
    Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Default Credentials
-   **Admin Email:** `admin@gmail.com`
-   **Password:** `admin123@`

## Future Enhancements
-   Integration with IoT sensors for real-time water usage tracking.
-   Advanced feature selection for multi-variable analysis.
