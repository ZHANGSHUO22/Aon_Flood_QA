import folium
from data_pipeline import build_krnov_exposure_data
from qa_model import run_qa_model

def generate_interactive_map(df_results, output_file="Aon_Krnov_QA_Report.html"):
    """
    Plots the anomalies predicted by the model onto a real interactive map.
    """
    print(f"\n[Export] Generating Krnov visual QA report map...")

    # Filter out the anomalies "caught" by our LightGBM model
    anomalies = df_results[df_results['Predicted_Anomaly'] == 1]

    if anomalies.empty:
        print("[Export] No anomalies detected.")
        return

    # Initialize map center around the mean coordinates of Krnov
    center_lat, center_lon = anomalies['Latitude'].mean(), anomalies['Longitude'].mean()
    m = folium.Map(location=[center_lat, center_lon], zoom_start=14, tiles='CartoDB dark_matter')

    # Plot anomaly points
    for _, row in anomalies.iterrows():
        popup_html = (
            f"<div style='width:200px'>"
            f"<b>Exposure ID:</b> {row['Exposure_ID']}<br>"
            f"<b>Elevation:</b> {row['Elevation_m']:.1f} m<br>"
            f"<b>Dist to River:</b> {row['Dist_to_River_m']:.1f} m<br>"
            f"<b>Flood Depth:</b> <span style='color:red;'>{row['Model_Flood_Depth_m']:.2f} m</span><br>"
            f"<hr><b>Alert:</b> Physics Violation Detected!"
            f"</div>"
        )

        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=5,
            color='#FF4500', # Warning Red-Orange color
            fill=True,
            fill_color='#FF4500',
            fill_opacity=0.8,
            popup=folium.Popup(popup_html, max_width=300),
            tooltip="Click for details"
        ).add_to(m)

    m.save(output_file)
    print(f"[Export] Success! Please open the generated map file in your browser: {output_file}\n")

if __name__ == "__main__":
    print("="*50)
    print(" Aon Impact Forecasting - Automated QA Pipeline")
    print(" Target: Krnov, Czechia (Storm Boris Retrospective)")
    print("="*50)

    # 1. Run the data pipeline
    df_exposure = build_krnov_exposure_data()

    # 2. Run the QA machine learning model
    model, df_eval_results = run_qa_model(df_exposure)

    # 3. Export the interactive visualization map
    generate_interactive_map(df_eval_results)
