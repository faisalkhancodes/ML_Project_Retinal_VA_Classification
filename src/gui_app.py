"""
src/gui_app.py
==============
Interactive Desktop Clinical GUI for Predicting Visual Acuity Group (grouped_VA)
from Patient Demographic and Retinal OCT Biomarkers.

Loads the trained best_model.joblib checkpoint, presents a clean desktop form
with clinical presets, and outputs predicted Visual Acuity Group with confidence.
"""

from pathlib import Path
import json
import joblib
import pandas as pd
import tkinter as tk
from tkinter import messagebox, ttk


class VAPredictorGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Retinal Visual Acuity (grouped_VA) Clinical Decision Support")
        self.root.geometry("640x720")
        self.root.minsize(580, 600)

        self.base_dir = Path(__file__).resolve().parent.parent
        self.checkpoint_path = self.base_dir / "checkpoints" / "best_model.joblib"
        self.test_path = self.base_dir / "data" / "processed" / "test.csv"

        self.pipeline = None
        self.feature_cols = []
        self.model_name = "Not Loaded"
        self.entries = {}
        self.test_df = None

        self.load_model()
        self.build_ui()

    def load_model(self):
        if self.checkpoint_path.exists():
            try:
                artifact = joblib.load(self.checkpoint_path)
                self.pipeline = artifact["pipeline"]
                self.feature_cols = artifact["feature_cols"]
                self.model_name = artifact.get("model_name", "Best Model")
            except Exception as e:
                print(f"Error loading checkpoint: {e}")

        if self.test_path.exists():
            try:
                self.test_df = pd.read_csv(self.test_path)
            except Exception:
                pass

    def build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")

        # Header Frame
        header_frame = ttk.Frame(self.root, padding="16 12 16 8")
        header_frame.pack(fill="x")

        title = ttk.Label(
            header_frame,
            text="Retinal Visual Acuity (grouped_VA) Predictor",
            font=("Segoe UI", 14, "bold"),
            foreground="#1a365d"
        )
        title.pack(anchor="w")

        subtitle = ttk.Label(
            header_frame,
            text=f"Moorfields Eye Hospital (MEH) Dataset • Model: {self.model_name}",
            font=("Segoe UI", 9),
            foreground="#4a5568"
        )
        subtitle.pack(anchor="w", pady=(2, 0))

        # Preset Buttons Frame
        preset_frame = ttk.LabelFrame(self.root, text=" Quick Presets / Examples ", padding=8)
        preset_frame.pack(fill="x", padx=16, pady=4)

        btn_row = ttk.Frame(preset_frame)
        btn_row.pack(fill="x")
        ttk.Button(btn_row, text="Good VA Sample", command=self.load_good_preset).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Severe VA Sample", command=self.load_severe_preset).pack(side="left", padx=4)
        ttk.Button(btn_row, text="Random Test Patient", command=self.load_random_sample).pack(side="left", padx=4)

        # Scrollable form container
        container = ttk.LabelFrame(self.root, text=" Patient Demographics & OCT Biomarkers ", padding=10)
        container.pack(fill="both", expand=True, padx=16, pady=6)

        canvas = tk.Canvas(container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        self.form_frame = ttk.Frame(canvas)

        self.form_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=self.form_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # If model features are available, populate them; otherwise use default columns
        cols = self.feature_cols if self.feature_cols else [
            "DaysSinceBaseline", "Eye", "FirstTreatedEye", "Gender",
            "Neurosensory", "RPE", "IRF", "SRF", "SHRM",
            "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED",
            "grouped_ethnicity", "grouped_age"
        ]

        defaults = {
            "DaysSinceBaseline": "0",
            "Eye": "Left",
            "FirstTreatedEye": "Left",
            "Gender": "Female",
            "Neurosensory": "5800000",
            "RPE": "500000",
            "IRF": "3000",
            "SRF": "5000",
            "SHRM": "20000",
            "Drusenoid_PED": "80000",
            "Serous_PED": "0",
            "Fibrovascular_PED": "750000",
            "grouped_ethnicity": "White",
            "grouped_age": "70-79"
        }

        for idx, col in enumerate(cols):
            lbl_text = col.replace("_", " ") + ":"
            ttk.Label(self.form_frame, text=lbl_text, width=26, anchor="w").grid(
                row=idx, column=0, padx=6, pady=3, sticky="w"
            )
            entry = ttk.Entry(self.form_frame, width=24)
            entry.insert(0, defaults.get(col, "0"))
            entry.grid(row=idx, column=1, padx=6, pady=3, sticky="ew")
            self.entries[col] = entry

        # Bottom Action and Result Frame
        bottom_frame = ttk.Frame(self.root, padding="16 8 16 16")
        bottom_frame.pack(fill="x")

        predict_btn = tk.Button(
            bottom_frame,
            text="  RUN PREDICTION  ",
            command=self.predict,
            bg="#2b6cb0",
            fg="white",
            font=("Segoe UI", 11, "bold"),
            padx=14,
            pady=6,
            relief="raised"
        )
        predict_btn.pack(side="left", padx=(0, 12))

        self.result_badge = tk.Label(
            bottom_frame,
            text="Predicted grouped_VA: -",
            font=("Segoe UI", 12, "bold"),
            bg="#edf2f7",
            fg="#2d3748",
            padx=12,
            pady=6,
            relief="groove"
        )
        self.result_badge.pack(side="left", fill="x", expand=True)

    def set_values(self, values_dict: dict):
        for col, val in values_dict.items():
            if col in self.entries:
                self.entries[col].delete(0, tk.END)
                self.entries[col].insert(0, str(val))

    def load_good_preset(self):
        self.set_values({
            "DaysSinceBaseline": "0",
            "Eye": "Right",
            "FirstTreatedEye": "Right",
            "Gender": "Female",
            "Neurosensory": "6400000",
            "RPE": "560000",
            "IRF": "800",
            "SRF": "1200",
            "SHRM": "8000",
            "Drusenoid_PED": "20000",
            "Serous_PED": "0",
            "Fibrovascular_PED": "350000",
            "grouped_ethnicity": "White",
            "grouped_age": "60-69"
        })
        self.predict()

    def load_severe_preset(self):
        self.set_values({
            "DaysSinceBaseline": "365",
            "Eye": "Left",
            "FirstTreatedEye": "Left",
            "Gender": "Male",
            "Neurosensory": "4600000",
            "RPE": "410000",
            "IRF": "18000",
            "SRF": "24000",
            "SHRM": "160000",
            "Drusenoid_PED": "240000",
            "Serous_PED": "4000",
            "Fibrovascular_PED": "1900000",
            "grouped_ethnicity": "White",
            "grouped_age": "ge80"
        })
        self.predict()

    def load_random_sample(self):
        if self.test_df is not None and len(self.test_df) > 0:
            sample = self.test_df.sample(1).iloc[0]
            val_dict = {col: sample[col] for col in self.entries if col in sample and pd.notna(sample[col])}
            self.set_values(val_dict)
            self.predict()
            actual = sample.get("grouped_VA", "Unknown")
            curr = self.result_badge.cget("text")
            self.result_badge.config(text=f"{curr} (Actual: {actual})")
        else:
            messagebox.showinfo("Info", "Test dataset not loaded. Run train.py first.")

    def predict(self):
        if self.pipeline is None:
            messagebox.showerror("Error", "Model checkpoint not found. Please run src/train.py first.")
            return

        row_data = {}
        for col, entry in self.entries.items():
            val = entry.get().strip()
            if val == "" or val.lower() == "nan":
                row_data[col] = float("nan")
            else:
                try:
                    row_data[col] = float(val)
                except ValueError:
                    row_data[col] = val

        df_input = pd.DataFrame([row_data], columns=self.feature_cols)
        try:
            pred = self.pipeline.predict(df_input)[0]
            pred_str = str(pred)

            # Visual color indicator
            if "70" in pred_str:
                bg = "#c6f6d5"
                fg = "#22543d"
            elif "53" in pred_str:
                bg = "#feebc8"
                fg = "#7b341e"
            else:
                bg = "#fed7d7"
                fg = "#742a2a"

            self.result_badge.config(
                text=f"Predicted grouped_VA: {pred_str}",
                bg=bg,
                fg=fg
            )
        except Exception as exc:
            messagebox.showerror("Prediction Error", str(exc))


def main():
    root = tk.Tk()
    app = VAPredictorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
