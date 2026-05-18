"""
Download Student Performance dataset from online sources
"""

import pandas as pd
import os

def create_sample_data():
    """
    Create a sample student performance dataset
    In production, you would download from Kaggle or other sources
    """
    import numpy as np
    np.random.seed(42)
    
    n_students = 500
    
    data = {
        'StudyHours': np.random.uniform(1, 10, n_students),
        'Attendance': np.random.uniform(40, 100, n_students),
        'SleepDuration': np.random.uniform(4, 10, n_students),
        'PreviousGrades': np.random.uniform(50, 100, n_students),
        'ExtracurricularActivities': np.random.randint(0, 5, n_students),
        'InternetAccess': np.random.choice([0, 1], n_students, p=[0.3, 0.7]),
        'FamilySupport': np.random.choice([0, 1, 2], n_students),  # 0=Low, 1=Medium, 2=High
    }
    
    # Create target variable with some realistic relationship
    X = pd.DataFrame(data)
    y = (
        2 * X['StudyHours'] +
        0.3 * X['Attendance'] +
        1.5 * X['SleepDuration'] +
        0.5 * X['PreviousGrades'] +
        2 * X['ExtracurricularActivities'] +
        5 * X['InternetAccess'] +
        3 * X['FamilySupport'] +
        np.random.normal(0, 5, n_students)  # Add noise
    )
    
    # Clip scores to 0-100 range
    y = np.clip(y, 0, 100)
    
    X['ExamScore'] = y
    
    return X

def save_data(df, filepath):
    """Save dataframe to CSV"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:\n{df.head()}")
    return df

if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), 'student_performance.csv')
    
    print("Creating Student Performance Dataset...")
    df = create_sample_data()
    save_data(df, data_path)
    
    print("\nDataset Info:")
    print(df.info())
    print("\nBasic Statistics:")
    print(df.describe())
