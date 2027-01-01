# 🌾 Smart Pest Surveillance and Pesticide Recommendation System

An AI and IoT-based solution that monitors farm environmental conditions, predicts pest risk and recommends suitable pesticides.

The system analyzes soil moisture, temperature, humidity and crop type to identify potential pest threats. This helps farmers make data-driven decisions, reduce crop loss and improve agricultural productivity.

## 📌 Project Overview

Pest infestations are a major cause of crop damage. Traditional pest monitoring is manual and often detects problems too late.

This system provides a smart farming solution by:

* Monitoring environmental conditions
* Predicting pest risk
* Recommending pesticides based on crop and environmental parameters

It uses Machine Learning and IoT sensor data to assist farmers in early pest detection and management.

## 🎯 Objectives

* Monitor farm conditions using IoT sensors
* Analyze environmental data (temperature, humidity, soil moisture)
* Predict possible pest infestations
* Recommend pesticides based on crop type and conditions
* Provide a user-friendly dashboard for farmers

## 🛠 Technologies Used

* **Language:** Python
* **Libraries:** NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn
* **Dashboard:** Streamlit
* **IoT components:** Soil moisture sensor, temperature sensor, humidity sensor, microcontroller (Arduino / ESP32)

## ⚙️ How It Works

1. IoT sensors collect environmental data from the farm: soil moisture, temperature and humidity, along with the selected crop type.
2. The Machine Learning model analyzes the conditions.
3. The system predicts possible pest risk and suggests suitable pesticides for the selected crop.
4. Results are displayed on an interactive Streamlit dashboard.

## 📊 Features

* Real-time environmental monitoring
* Pest risk prediction
* Pesticide recommendation system
* Crop-based pesticide suggestions
* Interactive dashboard visualization
* Data-driven agricultural decision support

## 📂 Project Structure

```text
Smart_Pest_Surveillance/
│
├── app_streamlit.py
├── sensor_reader.py
├── train_pesticide_model_full.py
├── Smart_Pesticide_MultiRecommend.csv
├── pest_prediction_model_full.joblib
├── pest_prediction_model_light.joblib
├── pesticide_map.joblib
├── requirements.txt
├── LICENSE
└── README.md
```

## ▶️ Installation and Usage

```bash
git clone https://github.com/PranavR07-dot/Smart_Pest_Surveillance.git
cd Smart_Pest_Surveillance
pip install -r requirements.txt
streamlit run app_streamlit.py
```

The dashboard will open in your browser.

## 📈 Results

The system analyzes environmental conditions and predicts pest risk. It also recommends pesticides based on crop selection and environmental parameters, helping farmers take timely preventive measures.

## 🔮 Future Scope

* Integration with real-time IoT devices
* Mobile application for farmers
* SMS alerts for pest risk warnings
* AI-based crop disease detection using images

## 📄 Research Publication

**Smart Pest Surveillance System**, published at ICITSC (FusionX Global) 2025.

## 👨‍💻 Author

**Pranav Mahadev Raikar**
B.Tech Computer Science and Design, Dr. D.Y. Patil Vidyapeeth, Pune

Email: pranavraikar70@gmail.com

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
