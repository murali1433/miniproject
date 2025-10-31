#!/usr/bin/env python3
# python "C:\Users\Praveen\OneDrive\Desktop\projects\Municipality Tax Collection system\Muralimini.py"
"""
Weather Prediction using a simple Bayesian Network (Naive-Bayes style)
Tkinter GUI front-end for interactive predictions.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from datetime import datetime
import random

# -----------------------------
# Bayesian network parameters
# -----------------------------
PRIOR_RAIN = 0.30  # Prior probability P(Rain)

# Conditional probability tables (CPTs)
CPT_HUMIDITY = {
    'High': {'Rain': 0.85, 'NoRain': 0.30},
    'Low':  {'Rain': 0.15, 'NoRain': 0.70}
}

CPT_TEMPERATURE = {
    'Cold': {'Rain': 0.40, 'NoRain': 0.20},
    'Mild': {'Rain': 0.40, 'NoRain': 0.50},
    'Hot':  {'Rain': 0.20, 'NoRain': 0.30}
}


# -----------------------------
# Helper Functions
# -----------------------------
def discretize_humidity(humidity_pct: float) -> str:
    """Return 'High' or 'Low'."""
    return 'High' if humidity_pct >= 70 else 'Low'


def discretize_temperature(temp_c: float) -> str:
    """Return 'Cold' (<15), 'Mild' (15-25), 'Hot' (>25)."""
    if temp_c < 15:
        return 'Cold'
    elif temp_c <= 25:
        return 'Mild'
    else:
        return 'Hot'


def predict_rain_probability(humidity_pct: float, temp_c: float, prior=PRIOR_RAIN) -> dict:
    """Compute P(Rain | humidity, temp)."""
    hum_bin = discretize_humidity(humidity_pct)
    temp_bin = discretize_temperature(temp_c)

    # Likelihoods
    p_h_given_r = CPT_HUMIDITY[hum_bin]['Rain']
    p_h_given_nr = CPT_HUMIDITY[hum_bin]['NoRain']
    p_t_given_r = CPT_TEMPERATURE[temp_bin]['Rain']
    p_t_given_nr = CPT_TEMPERATURE[temp_bin]['NoRain']

    # Numerators
    num_rain = prior * p_h_given_r * p_t_given_r
    num_norain = (1 - prior) * p_h_given_nr * p_t_given_nr

    evidence = num_rain + num_norain
    if evidence == 0:
        prob_rain = 0.0
        prob_norain = 0.0
    else:
        prob_rain = num_rain / evidence
        prob_norain = num_norain / evidence

    return {
        'prob_rain': prob_rain,
        'prob_norain': prob_norain,
        'hum_bin': hum_bin,
        'temp_bin': temp_bin,
        'components': {
            'P(Rain)': prior,
            f"P(Humidity={hum_bin}|Rain)": p_h_given_r,
            f"P(Temp={temp_bin}|Rain)": p_t_given_r,
            'numerator_rain': num_rain,
            'numerator_norain': num_norain,
            'evidence': evidence
        }
    }


# -----------------------------
# Tkinter GUI
# -----------------------------
class WeatherBayesApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Weather Prediction - Bayesian Network")
        self.geometry("720x420")
        self.resizable(False, False)
        self.create_widgets()

    def create_widgets(self):
        pad = 10

        # Frame for inputs
        frm_inputs = ttk.LabelFrame(self, text="Inputs", padding=pad)
        frm_inputs.place(x=10, y=10, width=340, height=200)

        # Humidity
        ttk.Label(frm_inputs, text="Humidity (%)").place(x=10, y=10)
        self.humidity_var = tk.DoubleVar(value=65.0)
        ttk.Scale(frm_inputs, from_=0, to=100, orient='horizontal', variable=self.humidity_var).place(x=10, y=40, width=300)
        ttk.Entry(frm_inputs, width=6, textvariable=self.humidity_var).place(x=320, y=36)

        # Temperature
        ttk.Label(frm_inputs, text="Temperature (°C)").place(x=10, y=80)
        self.temp_var = tk.DoubleVar(value=22.0)
        ttk.Scale(frm_inputs, from_=-10, to=50, orient='horizontal', variable=self.temp_var).place(x=10, y=110, width=300)
        ttk.Entry(frm_inputs, width=6, textvariable=self.temp_var).place(x=320, y=106)

        # Prior
        ttk.Label(frm_inputs, text="Prior P(Rain)").place(x=10, y=150)
        self.prior_var = tk.DoubleVar(value=PRIOR_RAIN)
        ttk.Spinbox(frm_inputs, from_=0.0, to=1.0, increment=0.01, textvariable=self.prior_var, width=6).place(x=120, y=150)

        # Buttons
        ttk.Button(self, text="Predict", command=self.on_predict).place(x=380, y=30, width=120, height=36)
        ttk.Button(self, text="Random Sample", command=self.random_sample).place(x=380, y=76, width=120, height=30)
        ttk.Button(self, text="Save Report", command=self.save_report).place(x=380, y=118, width=120, height=30)
        ttk.Button(self, text="Quit", command=self.destroy).place(x=380, y=160, width=120, height=30)

        # Results
        frm_results = ttk.LabelFrame(self, text="Prediction", padding=pad)
        frm_results.place(x=10, y=220, width=700, height=190)

        ttk.Label(frm_results, text="Rain Probability:").place(x=10, y=10)
        self.prob_label = ttk.Label(frm_results, text="0.00%", font=(None, 18, 'bold'))
        self.prob_label.place(x=160, y=6)

        self.pb = ttk.Progressbar(frm_results, orient='horizontal', length=400, mode='determinate')
        self.pb.place(x=10, y=50)

        self.explain_text = tk.Text(frm_results, wrap='word', height=6)
        self.explain_text.place(x=430, y=10, width=250, height=140)
        self.explain_text.insert('1.0', 'Explanation will appear here...')
        self.explain_text.config(state='disabled')

    def on_predict(self):
        try:
            humidity = float(self.humidity_var.get())
            temp_c = float(self.temp_var.get())
            prior = float(self.prior_var.get())
        except Exception as e:
            messagebox.showerror("Input error", f"Invalid input: {e}")
            return

        res = predict_rain_probability(humidity, temp_c, prior)
        prob = res['prob_rain']

        # Update UI
        pct_text = f"{prob*100:5.1f}%"
        self.prob_label.config(text=pct_text)
        self.pb['value'] = prob*100

        # Explanation
        comps = res['components']
        expl = [
            f"Inputs: Humidity={humidity:.1f}%, Temperature={temp_c:.1f}°C",
            f"Discretized: Humidity={res['hum_bin']}, Temp={res['temp_bin']}",
            "",
            f"P(Rain) prior = {comps['P(Rain)']:.3f}",
            f"P(Humidity={res['hum_bin']} | Rain) = {comps[f'P(Humidity={res['hum_bin']}|Rain)']:.3f}",
            f"P(Temp={res['temp_bin']} | Rain) = {comps[f'P(Temp={res['temp_bin']}|Rain)']:.3f}",
            "",
            f"Numerator (Rain) = {comps['numerator_rain']:.6f}",
            f"Numerator (NoRain) = {comps['numerator_norain']:.6f}",
            f"Evidence (sum) = {comps['evidence']:.6f}",
            "",
            f"=> P(Rain | data) = {prob:.4f}    (Decision: {'Rain likely' if prob>=0.5 else 'No rain likely'})"
        ]

        self.explain_text.config(state='normal')
        self.explain_text.delete('1.0', tk.END)
        self.explain_text.insert('1.0', '\n'.join(expl))
        self.explain_text.config(state='disabled')

    def random_sample(self):
        h = random.uniform(20, 100)
        t = random.uniform(5, 35)
        self.humidity_var.set(round(h, 1))
        self.temp_var.set(round(t, 1))
        self.on_predict()

    def save_report(self):
        try:
            humidity = float(self.humidity_var.get())
            temp_c = float(self.temp_var.get())
            prior = float(self.prior_var.get())
        except Exception as e:
            messagebox.showerror("Input error", f"Invalid input: {e}")
            return

        res = predict_rain_probability(humidity, temp_c, prior)
        prob = res['prob_rain']

        report_lines = [
            "Weather Prediction Report",
            f"Generated: {datetime.now().isoformat()}",
            "",
            f"Humidity: {humidity:.1f}%",
            f"Temperature: {temp_c:.1f} °C",
            f"Discretized: Humidity={res['hum_bin']}, Temp={res['temp_bin']}",
            "",
            f"P(Rain | data) = {prob:.4f} ({prob*100:.1f}%)",
            "",
            "Model components:"
        ]
        for k, v in res['components'].items():
            report_lines.append(f"  {k}: {v}")

        default_name = f"weather_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        path = filedialog.asksaveasfilename(defaultextension='.txt',
                                            initialfile=default_name,
                                            filetypes=[('Text files', '*.txt'), ('All files', '*.*')])
        if path:
            with open(path, 'w') as f:
                f.write('\n'.join(report_lines))
            messagebox.showinfo("Saved", f"Report saved to: {path}")


if __name__ == '__main__':
    app = WeatherBayesApp()
    app.mainloop()
