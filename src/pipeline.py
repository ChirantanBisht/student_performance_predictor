"""
Student Performance Predictor - Main ML Pipeline
Comprehensive analysis, feature engineering, and model training
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class StudentPerformanceAnalyzer:
    """Complete ML pipeline for student performance prediction"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        
    def load_data(self):
        """Load dataset"""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path)
        print(f"Data shape: {self.df.shape}")
        print(f"\nDataset Info:\n{self.df.info()}")
        print(f"\nBasic Statistics:\n{self.df.describe()}")
        return self.df
    
    def data_cleaning(self):
        """Clean and validate data"""
        print("\n" + "="*60)
        print("DATA CLEANING")
        print("="*60)
        
        # Check missing values
        print("\nMissing values:")
        print(self.df.isnull().sum())
        
        # Remove any NaN values
        self.df = self.df.dropna()
        print(f"Data shape after removing NaN: {self.df.shape}")
        
        # Check for duplicates
        duplicates = self.df.duplicated().sum()
        print(f"Duplicate rows: {duplicates}")
        self.df = self.df.drop_duplicates()
        
        return self.df
    
    def exploratory_analysis(self):
        """Perform EDA"""
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        # Correlation analysis
        print("\nCorrelation with Exam Score:")
        corr = self.df.corr()['ExamScore'].sort_values(ascending=False)
        print(corr)
        
        # Create correlation heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(self.df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
        plt.title('Feature Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(self.data_path), '..', 'screenshots', 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
        print("Saved: correlation_heatmap.png")
        plt.close()
        
        # Distribution of exam scores
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.hist(self.df['ExamScore'], bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Exam Score')
        plt.ylabel('Frequency')
        plt.title('Distribution of Exam Scores')
        
        plt.subplot(1, 2, 2)
        plt.boxplot(self.df['ExamScore'])
        plt.ylabel('Exam Score')
        plt.title('Exam Score Boxplot')
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(self.data_path), '..', 'screenshots', 'score_distribution.png'), dpi=300, bbox_inches='tight')
        print("Saved: score_distribution.png")
        plt.close()
        
        # Study hours vs exam score
        plt.figure(figsize=(10, 5))
        plt.scatter(self.df['StudyHours'], self.df['ExamScore'], alpha=0.6)
        plt.xlabel('Study Hours')
        plt.ylabel('Exam Score')
        plt.title('Study Hours vs Exam Score')
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(self.data_path), '..', 'screenshots', 'study_vs_score.png'), dpi=300, bbox_inches='tight')
        print("Saved: study_vs_score.png")
        plt.close()
    
    def feature_engineering(self):
        """Create derived features and prepare data"""
        print("\n" + "="*60)
        print("FEATURE ENGINEERING")
        print("="*60)
        
        # Create new features
        self.df['study_efficiency'] = self.df['ExamScore'] / (self.df['StudyHours'] + 1)
        self.df['health_score'] = (self.df['SleepDuration'] + self.df['Attendance'] / 10) / 2
        
        # Normalize numerical features (except target)
        numerical_cols = ['StudyHours', 'Attendance', 'SleepDuration', 'PreviousGrades', 
                         'study_efficiency', 'health_score']
        
        print("\nFeatures created and ready for modeling")
        print(f"Total features: {self.df.shape[1]}")
        print(f"\nDataframe columns:\n{self.df.columns.tolist()}")
        
        return self.df
    
    def prepare_data(self):
        """Prepare train/test split and scaling"""
        print("\n" + "="*60)
        print("DATA PREPARATION")
        print("="*60)
        
        # Separate features and target
        X = self.df.drop('ExamScore', axis=1)
        y = self.df['ExamScore']
        
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print(f"Training set size: {self.X_train.shape}")
        print(f"Test set size: {self.X_test.shape}")
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("Features scaled successfully")
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def train_models(self):
        """Train regression models"""
        print("\n" + "="*60)
        print("MODEL TRAINING")
        print("="*60)
        
        # Linear Regression
        print("\nTraining Linear Regression...")
        lr_model = LinearRegression()
        lr_model.fit(self.X_train_scaled, self.y_train)
        self.models['Linear Regression'] = lr_model
        print("✓ Linear Regression trained")
        
        # Random Forest Regressor
        print("\nTraining Random Forest Regressor...")
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf_model.fit(self.X_train_scaled, self.y_train)
        self.models['Random Forest'] = rf_model
        print("✓ Random Forest trained")
        
        return self.models
    
    def evaluate_models(self):
        """Evaluate all models"""
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        for model_name, model in self.models.items():
            print(f"\n{model_name}:")
            print("-" * 40)
            
            # Train predictions
            y_train_pred = model.predict(self.X_train_scaled)
            # Test predictions
            y_test_pred = model.predict(self.X_test_scaled)
            
            # Metrics
            train_mae = mean_absolute_error(self.y_train, y_train_pred)
            test_mae = mean_absolute_error(self.y_test, y_test_pred)
            
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
            
            train_r2 = r2_score(self.y_train, y_train_pred)
            test_r2 = r2_score(self.y_test, y_test_pred)
            
            self.results[model_name] = {
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'predictions': y_test_pred
            }
            
            print(f"Train MAE: {train_mae:.4f} | Test MAE: {test_mae:.4f}")
            print(f"Train RMSE: {train_rmse:.4f} | Test RMSE: {test_rmse:.4f}")
            print(f"Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f}")
    
    def visualize_results(self):
        """Create visualizations for model results"""
        print("\n" + "="*60)
        print("VISUALIZATION")
        print("="*60)
        
        # Model comparison
        models_names = list(self.results.keys())
        metrics = ['test_mae', 'test_rmse', 'test_r2']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        for idx, metric in enumerate(metrics):
            values = [self.results[m][metric] for m in models_names]
            axes[idx].bar(models_names, values, color=['#1f77b4', '#ff7f0e'])
            axes[idx].set_title(f'{metric.upper()}')
            axes[idx].set_ylabel('Score')
            for i, v in enumerate(values):
                axes[idx].text(i, v, f'{v:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(self.data_path), '..', 'screenshots', 'model_comparison.png'), dpi=300, bbox_inches='tight')
        print("Saved: model_comparison.png")
        plt.close()
        
        # Actual vs Predicted for best model (Random Forest)
        rf_pred = self.results['Random Forest']['predictions']
        plt.figure(figsize=(10, 6))
        plt.scatter(self.y_test, rf_pred, alpha=0.6)
        plt.plot([self.y_test.min(), self.y_test.max()], [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Exam Score')
        plt.ylabel('Predicted Exam Score')
        plt.title('Random Forest: Actual vs Predicted')
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(self.data_path), '..', 'screenshots', 'actual_vs_predicted.png'), dpi=300, bbox_inches='tight')
        print("Saved: actual_vs_predicted.png")
        plt.close()
        
        # Feature importance (Random Forest)
        rf_model = self.models['Random Forest']
        feature_names = self.X_train.columns
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)[::-1][:10]  # Top 10
        
        plt.figure(figsize=(10, 6))
        plt.title('Top 10 Feature Importance (Random Forest)')
        plt.bar(range(10), importances[indices], align='center')
        plt.xticks(range(10), feature_names[indices], rotation=45, ha='right')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(self.data_path), '..', 'screenshots', 'feature_importance.png'), dpi=300, bbox_inches='tight')
        print("Saved: feature_importance.png")
        plt.close()
    
    def save_models(self):
        """Save trained models"""
        print("\n" + "="*60)
        print("SAVING MODELS")
        print("="*60)
        
        src_dir = os.path.join(os.path.dirname(self.data_path), '..', 'src')
        os.makedirs(src_dir, exist_ok=True)
        
        for model_name, model in self.models.items():
            filename = os.path.join(src_dir, f"{model_name.lower().replace(' ', '_')}_model.pkl")
            with open(filename, 'wb') as f:
                pickle.dump(model, f)
            print(f"Saved: {filename}")
        
        # Save scaler
        scaler_file = os.path.join(src_dir, 'scaler.pkl')
        with open(scaler_file, 'wb') as f:
            pickle.dump(self.scaler, f)
        print(f"Saved: {scaler_file}")
    
    def generate_report(self):
        """Generate analysis report"""
        print("\n" + "="*60)
        print("ANALYSIS REPORT")
        print("="*60)
        
        print(f"\nDataset: {self.data_path}")
        print(f"Total samples: {len(self.df)}")
        print(f"Total features: {self.X_train.shape[1]}")
        
        print("\nModel Performance Summary:")
        print("-" * 60)
        for model_name, results in self.results.items():
            print(f"\n{model_name}:")
            print(f"  Test MAE: {results['test_mae']:.4f}")
            print(f"  Test RMSE: {results['test_rmse']:.4f}")
            print(f"  Test R² Score: {results['test_r2']:.4f}")
        
        # Find best model
        best_model = max(self.results.items(), key=lambda x: x[1]['test_r2'])
        print(f"\n{'='*60}")
        print(f"BEST MODEL: {best_model[0]}")
        print(f"R² Score: {best_model[1]['test_r2']:.4f}")
        print(f"{'='*60}")
    
    def run_pipeline(self):
        """Execute complete pipeline"""
        print("\n" + "🚀 "*20)
        print("STUDENT PERFORMANCE PREDICTION - COMPLETE PIPELINE")
        print("🚀 "*20 + "\n")
        
        self.load_data()
        self.data_cleaning()
        self.exploratory_analysis()
        self.feature_engineering()
        self.prepare_data()
        self.train_models()
        self.evaluate_models()
        self.visualize_results()
        self.save_models()
        self.generate_report()
        
        print("\n" + "✓ "*20)
        print("PIPELINE COMPLETE!")
        print("✓ "*20)

if __name__ == "__main__":
    # First create the dataset
    from data.download_data import create_sample_data, save_data
    
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'student_performance.csv')
    
    if not os.path.exists(data_path):
        print("Creating dataset...")
        df = create_sample_data()
        save_data(df, data_path)
    
    # Run analysis pipeline
    analyzer = StudentPerformanceAnalyzer(data_path)
    analyzer.run_pipeline()
