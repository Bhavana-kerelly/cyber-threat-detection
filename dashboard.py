import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import pandas as pd
from sklearn import preprocessing
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn import svm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import numpy as np

class CyberThreatDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("Cyber Threat Detection Dashboard")
        self.root.geometry("900x700")
        self.root.configure(bg='#2c3e50')
        
        self.dataset = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.results = {}
        self.feature_extractor = None # To store the trained TF-IDF Vectorizer
        self.trained_models = {}      # To store all trained models
        self.label_encoder = None     # To store the trained LabelEncoder
        self.label_names = []         # To store the original label names
        
        self.create_ui()
        
    def create_ui(self):
        # Header
        header = tk.Label(self.root, text="🛡️ CYBER THREAT DETECTION SYSTEM", 
                         font=("Arial", 18, "bold"), bg="#34495e", fg="white", pady=15)
        header.pack(fill=tk.X)
        
        # Main Frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Dataset Section
        dataset_frame = ttk.LabelFrame(main_frame, text="📊 Dataset Management", padding=10)
        dataset_frame.pack(fill=tk.X, pady=10)
        
        ttk.Button(dataset_frame, text="Load Dataset", command=self.load_dataset, width=30).pack(pady=5)
        self.dataset_label = tk.Label(dataset_frame, text="No dataset loaded", fg="#e74c3c")
        self.dataset_label.pack()
        
        # Models Section
        models_frame = ttk.LabelFrame(main_frame, text="🤖 Train Models", padding=10)
        models_frame.pack(fill=tk.X, pady=10)
        
        button_frame = tk.Frame(models_frame)
        button_frame.pack(fill=tk.X)
        
        models = [
            ("SVM", self.train_svm),
            ("KNN", self.train_knn),
            ("Decision Tree", self.train_dt),
            ("Random Forest", self.train_rf),
            ("Naïve Bayes", self.train_nb)
        ]
        
        for name, cmd in models:
            ttk.Button(button_frame, text=name, command=cmd, width=14).pack(side=tk.LEFT, padx=5, pady=5)
            
        # Threat Detection Section (New Block)
        detection_frame = ttk.LabelFrame(main_frame, text="🚨 Live Threat Detection", padding=10)
        detection_frame.pack(fill=tk.X, pady=10)
        
        # Add a button to trigger threat detection
        ttk.Button(detection_frame, text="Detect Threat for New Event Profile", command=self.detect_threat, width=40).pack(pady=5)
        
        # Results Section
        results_frame = ttk.LabelFrame(main_frame, text="📈 Results", padding=10)
        results_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Results Text
        self.results_text = tk.Text(results_frame, height=15, width=90, bg="#ecf0f1", font=("Courier", 10))
        self.results_text.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=self.results_text.yview)
        self.results_text['yscrollcommand'] = scrollbar.set
        
        # Comparison Button
        ttk.Button(main_frame, text="📊 Show Comparison Graph", command=self.show_comparison).pack(pady=10)
        
    def load_dataset(self):
        file_path = filedialog.askopenfilename(
            initialdir="SOURCE CODE/SOURCE CODE/CyberThreat/datasets/",
            filetypes=[("CSV files", "*.csv")]
        )
        
        if file_path:
            try:
                self.dataset = pd.read_csv(file_path)
                self.prepare_data()
                self.dataset_label.config(text=f"✅ Loaded: {file_path.split('/')[-1]}", fg="#27ae60")
                self.print_result(f"Dataset loaded successfully!\nShape: {self.dataset.shape}\nColumns: {list(self.dataset.columns)}\n")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load dataset: {str(e)}")
    
    def prepare_data(self):
        try:
            self.label_encoder = preprocessing.LabelEncoder()
            dataset = self.dataset.copy()
            
            # Handle labels column (usually 'labels' or similar)
            label_col = [col for col in dataset.columns if 'label' in col.lower()][0]
            self.label_names = dataset[label_col].unique() # Store original label names
            dataset[label_col] = self.label_encoder.fit_transform(dataset[label_col])
            
            cols = dataset.shape[1] - 1
            X = dataset.values[:, 0:cols]
            Y = dataset.values[:, cols].astype('int')
            
            # Convert to TF-IDF features
            doc = []
            for i in range(len(X)):
                strs = ' '.join([str(x) for x in X[i]])
                doc.append(strs)
            
            self.feature_extractor = TfidfVectorizer() # Store the vectorizer
            tfidf = self.feature_extractor.fit_transform(doc)
            X = tfidf.toarray()
            
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, Y, test_size=0.2, random_state=42
            )
            
            self.print_result(f"Data prepared:\n- Training samples: {len(self.X_train)}\n- Test samples: {len(self.X_test)}\n")
        except Exception as e:
            messagebox.showerror("Error", f"Data preparation failed: {str(e)}")
    
    def train_svm(self):
        if self.X_train is None:
            messagebox.showwarning("Warning", "Please load a dataset first!")
            return
        
        self.print_result("Training SVM...\n")
        try:
            model = svm.SVC(C=2.0, gamma='scale', kernel='linear', random_state=0)
            model.fit(self.X_train, self.y_train)
            self.trained_models["SVM"] = model # Store the model
            y_pred = model.predict(self.X_test)
            self.calculate_metrics("SVM", y_pred)
        except Exception as e:
            messagebox.showerror("Error", f"SVM training failed: {str(e)}")
    
    def train_knn(self):
        if self.X_train is None:
            messagebox.showwarning("Warning", "Please load a dataset first!")
            return
        
        self.print_result("Training KNN...\n")
        try:
            model = KNeighborsClassifier(n_neighbors=5)
            model.fit(self.X_train, self.y_train)
            self.trained_models["KNN"] = model # Store the model
            y_pred = model.predict(self.X_test)
            self.calculate_metrics("KNN", y_pred)
        except Exception as e:
            messagebox.showerror("Error", f"KNN training failed: {str(e)}")
    
    def train_dt(self):
        if self.X_train is None:
            messagebox.showwarning("Warning", "Please load a dataset first!")
            return
        
        self.print_result("Training Decision Tree...\n")
        try:
            model = DecisionTreeClassifier(random_state=42)
            model.fit(self.X_train, self.y_train)
            self.trained_models["Decision Tree"] = model # Store the model
            y_pred = model.predict(self.X_test)
            self.calculate_metrics("Decision Tree", y_pred)
        except Exception as e:
            messagebox.showerror("Error", f"Decision Tree training failed: {str(e)}")
    
    def train_rf(self):
        if self.X_train is None:
            messagebox.showwarning("Warning", "Please load a dataset first!")
            return
        
        self.print_result("Training Random Forest...\n")
        try:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(self.X_train, self.y_train)
            self.trained_models["Random Forest"] = model # Store the model
            y_pred = model.predict(self.X_test)
            self.calculate_metrics("Random Forest", y_pred)
        except Exception as e:
            messagebox.showerror("Error", f"Random Forest training failed: {str(e)}")
    
    def train_nb(self):
        if self.X_train is None:
            messagebox.showwarning("Warning", "Please load a dataset first!")
            return
        
        self.print_result("Training Naïve Bayes...\n")
        try:
            model = BernoulliNB()
            model.fit(self.X_train, self.y_train)
            self.trained_models["Naïve Bayes"] = model # Store the model
            y_pred = model.predict(self.X_test)
            self.calculate_metrics("Naïve Bayes", y_pred)
        except Exception as e:
            messagebox.showerror("Error", f"Naïve Bayes training failed: {str(e)}")
    
    # --- New Block for Threat Detection ---
    def detect_threat(self):
        if not self.trained_models or self.feature_extractor is None:
            messagebox.showwarning("Warning", "Please load a dataset and train at least one model first!")
            return

        # Simple way to select a trained model (you might want a dropdown in a real app)
        model_name = simpledialog.askstring("Model Selection", "Enter the name of the model to use (e.g., SVM, Random Forest):", parent=self.root)
        
        if model_name not in self.trained_models:
             best_model = max(self.results, key=lambda m: self.results[m]['f1']) if self.results else list(self.trained_models.keys())[0]
             use_model = messagebox.askyesno("Model Not Found", f"Model '{model_name}' not found. Use the best-performing model ({best_model})?")
             if use_model:
                 model_name = best_model
             else:
                 self.print_result("⚠️ Threat detection aborted by user.\n")
                 return

        model = self.trained_models.get(model_name)
        if model is None:
            messagebox.showerror("Error", "Selected model is not available.")
            return

        # Get the event profile string from the user
        event_profile = simpledialog.askstring(
            "Input Event Profile", 
            "Enter the event profile string (e.g., user_id timestamp source_ip dest_port bytes):", 
            parent=self.root
        )
        
        if event_profile:
            self.print_result(f"--- DETECTING THREAT using {model_name} ---\nInput: {event_profile}")
            try:
                # 1. Preprocess the new event profile (using the *fitted* TF-IDF vectorizer)
                # The input needs to be a list of documents (strings)
                new_doc = [event_profile]
                new_tfidf = self.feature_extractor.transform(new_doc)
                new_X = new_tfidf.toarray()
                
                # 2. Predict the threat class
                prediction = model.predict(new_X)[0]
                
                # 3. Decode the prediction back to the original label name
                # Check if the label encoder is available and has classes
                if self.label_encoder and hasattr(self.label_encoder, 'classes_'):
                    threat_label = self.label_encoder.inverse_transform([prediction])[0]
                else:
                    threat_label = f"Class {prediction}"
                
                # 4. Generate alert/result
                
                alert_status = "🚨 THREAT DETECTED!" if prediction != 0 else "✅ No Threat Detected (Normal)"

                # You can customize the 'Normal' label based on your dataset's labels
                if self.label_names.size > 0:
                    # Assuming the 'Normal' label is one of the decoded labels, e.g. label_names[0]
                    # This logic should be adapted based on which label corresponds to 'Normal'
                    normal_label = next((l for l in self.label_names if 'normal' in str(l).lower()), self.label_names[0] if self.label_names.size > 0 else "Normal")
                    if threat_label != normal_label:
                        alert_status = f"🚨 THREAT DETECTED! Type: {threat_label.upper()}"
                    else:
                        alert_status = f"✅ No Threat Detected (Type: {normal_label})"
                        
                self.print_result(f"""
{'*'*70}
{alert_status}
{'*'*70}
Predicted Class (Internal ID): {prediction}
Predicted Threat Label:        {threat_label}
Model Used:                    {model_name}
""")
                messagebox.showinfo("Detection Result", alert_status)
                
            except Exception as e:
                messagebox.showerror("Detection Error", f"Threat detection failed: {str(e)}")
                self.print_result(f"ERROR: Threat detection failed: {str(e)}\n")

    # --- End of New Block ---
    
    def calculate_metrics(self, model_name, y_pred):
        accuracy = accuracy_score(self.y_test, y_pred) * 100
        precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0) * 100
        recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0) * 100
        f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0) * 100
        
        self.results[model_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        
        result_str = f"""
{'='*70}
✅ {model_name.upper()} - Training Complete
{'='*70}
Accuracy:   {accuracy:7.2f}%
Precision:  {precision:7.2f}%
Recall:     {recall:7.2f}%
F1-Score:   {f1:7.2f}%
{'='*70}
"""
        self.print_result(result_str)
    
    def print_result(self, text):
        self.results_text.insert(tk.END, text + "\n")
        self.results_text.see(tk.END)
        self.root.update()
    
    def show_comparison(self):
        if not self.results:
            messagebox.showwarning("Warning", "No models trained yet!")
            return
        
        models = list(self.results.keys())
        accuracy = [self.results[m]['accuracy'] for m in models]
        precision = [self.results[m]['precision'] for m in models]
        recall = [self.results[m]['recall'] for m in models]
        f1 = [self.results[m]['f1'] for m in models]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        axes[0, 0].bar(models, accuracy, color='#3498db')
        axes[0, 0].set_title('Accuracy (%)')
        axes[0, 0].set_ylim([0, 100])
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        axes[0, 1].bar(models, precision, color='#e74c3c')
        axes[0, 1].set_title('Precision (%)')
        axes[0, 1].set_ylim([0, 100])
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        axes[1, 0].bar(models, recall, color='#2ecc71')
        axes[1, 0].set_title('Recall (%)')
        axes[1, 0].set_ylim([0, 100])
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        axes[1, 1].bar(models, f1, color='#f39c12')
        axes[1, 1].set_title('F1-Score (%)')
        axes[1, 1].set_ylim([0, 100])
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    app = CyberThreatDashboard(root)
    root.mainloop()