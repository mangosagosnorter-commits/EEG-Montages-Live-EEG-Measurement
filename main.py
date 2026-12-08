
# ============================================================
# EEG MONTAGES — LIVE EEG MEASUREMENT
# Educational EEG visualization and signal analysis dashboard
# ============================================================

import time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from scipy.signal import butter, sosfiltfilt
from plotly.subplots import make_subplots


# ============================================================
# 01. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EEG Montages — Live EEG Measurement",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1 {
        font-weight: 700;
        letter-spacing: -1px;
    }

    h2 {
        padding-top: 15px;
        border-bottom: 1px solid rgba(128,128,128,0.25);
        padding-bottom: 10px;
    }

    .section-description {
        color: #9299A6;
        font-size: 15px;
        margin-bottom: 20px;
    }

    .small-note {
        color: #9299A6;
        font-size: 12px;
    }

    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        padding: 15px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 02. DASHBOARD TITLE AND INTRODUCTION
# ============================================================

st.title("EEG Montages — Live EEG Measurement")

st.markdown(
    "An interactive educational environment for exploring "
    "electrical signal patterns, EEG montages, and brain-wave "
    "frequency activity."
)

st.caption(
    "Live-updating synthetic EEG demonstration | "
    "256 Hz sampling rate | Educational use"
)

st.info(
    "Data source: Simulated EEG signals. The dashboard generates "
    "artificial waveforms for learning and visualization. "
    "They are not measurements from a real person."
)

st.markdown("---")


# ============================================================
# 03. EEG FREQUENCY BANDS
# ============================================================

BANDS = {
    "Delta": (1, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 45)
}

BAND_COLORS = {
    "Delta": "#EAB308",
    "Theta": "#F97316",
    "Alpha": "#3B82F6",
    "Beta": "#16A34A",
    "Gamma": "#A855F7"
}

st.header("01. Understanding Brain-Wave Frequencies")

st.markdown(
    '<div class="section-description">'
    'EEG signals contain different frequency patterns. '
    'Select a frequency band to understand its range and '
    'how it appears in the graphs.'
    '</div>',
    unsafe_allow_html=True
)

band_columns = st.columns(5)

for column, (name, limits) in zip(
    band_columns, BANDS.items()
):
    with column:
        st.markdown(
            f"<h4 style='color:{BAND_COLORS[name]}'>"
            f"{name}</h4>",
            unsafe_allow_html=True
        )
        st.metric(
            "Frequency",
            f"{limits[0]}–{limits[1]} Hz"
        )

with st.expander("What do these frequency bands mean?"):

    st.markdown("""
    - **Delta (1–4 Hz):** Slow-frequency activity commonly
      associated with deep sleep.
    - **Theta (4–8 Hz):** Activity often studied in relation
      to memory and drowsiness.
    - **Alpha (8–13 Hz):** Often observed during relaxed
      wakefulness, particularly with eyes closed.
    - **Beta (13–30 Hz):** Faster activity commonly observed
      during alertness and active mental processing.
    - **Gamma (30–45 Hz):** Faster activity studied in
      relation to information processing and perception.

    These are general educational descriptions. Frequency
    bands do not independently identify someone's exact
    thoughts, emotions, or state of consciousness.
    """)


# ============================================================
# 04. SIDEBAR — INTERACTIVE SETTINGS
# ============================================================

st.sidebar.title("EEG Controls")

st.sidebar.markdown("### Recording Settings")

window_seconds = st.sidebar.select_slider(
    "Time window",
    options=[2, 5, 8, 10],
    value=5,
    format_func=lambda x: f"{x} seconds"
)

amplitude = st.sidebar.slider(
    "Signal amplitude",
    min_value=0.5,
    max_value=2.0,
    value=1.0,
    step=0.1
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Montage Selection")

CHANNELS = [
    "Fp1-F7",
    "F7-T3",
    "T3-T5",
    "T5-O1",
    "Fp2-F8",
    "F8-T4",
    "T4-T6",
    "T6-O2"
]

selected_channels = st.sidebar.multiselect(
    "Select EEG channels:",
    CHANNELS,
    default=CHANNELS[:4]
)

if not selected_channels:
    selected_channels = [CHANNELS[0]]

st.sidebar.markdown("---")

st.sidebar.markdown("### Signal Analysis")

analysis_channel = st.sidebar.selectbox(
    "Choose a channel for frequency analysis:",
    CHANNELS
)

show_filtered = st.sidebar.checkbox(
    "Show filtered frequency bands",
    value=True
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Display Information")

st.sidebar.write("Sampling rate: 256 Hz")
st.sidebar.write("Data points: 256 per second")
st.sidebar.write("Signal type: Synthetic")
st.sidebar.write("Update interval: 1 second")

st.sidebar.caption(
    "Adjust these controls to explore how the "
    "displayed signals change."
)


# ============================================================
# 05. SIGNAL GENERATION
# ============================================================

SAMPLING_RATE = 256

ELECTRODES = [
    "Fp1", "F7", "T3", "T5", "O1",
    "Fp2", "F8", "T4", "T6", "O2",
    "F3", "C3", "P3", "F4", "C4",
    "P4", "Fz", "Cz", "Pz"
]


def generate_eeg(duration, amplitude):

    sample_count = SAMPLING_RATE * duration

    # Generate time values
    current_time = time.time()

    t = np.arange(sample_count) / SAMPLING_RATE

    absolute_time = current_time - duration + t

    rng = np.random.default_rng(
        int(current_time * 1000) % (2**32)
    )

    electrodes = {}

    # Generate artificial signals for each electrode
    for index, electrode in enumerate(ELECTRODES):

        phase = index * 0.31

        # Slowly changing signal envelopes
        alpha_envelope = (
            0.7 + 0.3 * np.sin(
                2 * np.pi * 0.12 * absolute_time + phase
            )
        )

        beta_envelope = (
            0.7 + 0.3 * np.sin(
                2 * np.pi * 0.18 * absolute_time + phase
            )
        )

        gamma_envelope = (
            0.7 + 0.3 * np.sin(
                2 * np.pi * 0.10 * absolute_time + phase
            )
        )

        delta_wave = (
            7 * np.sin(
                2 * np.pi * 2 * absolute_time + phase
            )
        )

        theta_wave = (
            5 * np.sin(
                2 * np.pi * 6 * absolute_time + phase
            )
        )

        alpha_wave = (
            12 * alpha_envelope
            * np.sin(
                2 * np.pi * 10 * absolute_time + phase
            )
        )

        beta_wave = (
            6 * beta_envelope
            * np.sin(
                2 * np.pi * 20 * absolute_time + phase
            )
        )

        gamma_wave = (
            3 * gamma_envelope
            * np.sin(
                2 * np.pi * 38 * absolute_time + phase
            )
        )

        noise = rng.normal(
            0,
            1.5,
            sample_count
        )

        # Combine the artificial frequency components
        electrodes[electrode] = amplitude * (
            delta_wave
            + theta_wave
            + alpha_wave
            + beta_wave
            + gamma_wave
            + noise
        )

    # Construct bipolar montage channels
    montage_pairs = {
        "Fp1-F7": ("Fp1", "F7"),
        "F7-T3": ("F7", "T3"),
        "T3-T5": ("T3", "T5"),
        "T5-O1": ("T5", "O1"),
        "Fp2-F8": ("Fp2", "F8"),
        "F8-T4": ("F8", "T4"),
        "T4-T6": ("T4", "T6"),
        "T6-O2": ("T6", "O2")
    }

    montage = {}

    for name, (first, second) in montage_pairs.items():

        montage[name] = (
            electrodes[first] - electrodes[second]
        )

    return t, montage


# ============================================================
# 06. SIGNAL PROCESSING
# ============================================================

def filter_signal(signal, low, high):

    # Fourth-order Butterworth bandpass filter
    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=SAMPLING_RATE,
        output="sos"
    )

    filtered = sosfiltfilt(
        sos,
        signal
    )

    return filtered


def calculate_rms(signal):

    return np.sqrt(
        np.mean(signal ** 2)
    )


# ============================================================
# 07. EEG SIGNAL OVERVIEW
# ============================================================

st.header("02. EEG Signal Overview")

st.markdown(
    '<div class="section-description">'
    'The following measurements describe the generated '
    'signal data. Amplitude is displayed in arbitrary '
    'microvolt-like units for this simulation.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# 08. EEG MONTAGE AND LIVE TRACING
# ============================================================

@st.fragment(run_every="1s")
def live_eeg_display():

    t, montage = generate_eeg(
        window_seconds,
        amplitude
    )

    total_samples = len(t)

    st.caption(
        f"Displaying {total_samples:,} samples "
        f"across {window_seconds} seconds."
    )

    # --------------------------------------------------------
    # OVERVIEW METRICS
    # --------------------------------------------------------

    channel_data = montage[analysis_channel]

    alpha_signal = filter_signal(
        channel_data, 8, 13
    )

    beta_signal = filter_signal(
        channel_data, 13, 30
    )

    gamma_signal = filter_signal(
        channel_data, 30, 45
    )

    alpha_rms = calculate_rms(alpha_signal)
    beta_rms = calculate_rms(beta_signal)
    gamma_rms = calculate_rms(gamma_signal)

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Alpha Activity",
        f"{alpha_rms:.2f} µV*"
    )

    m2.metric(
        "Beta Activity",
        f"{beta_rms:.2f} µV*"
    )

    m3.metric(
        "Gamma Activity",
        f"{gamma_rms:.2f} µV*"
    )

    # --------------------------------------------------------
    # MONTAGE DISPLAY
    # --------------------------------------------------------

    st.subheader("03. EEG Montage Tracings")

    st.markdown(
        "Each line represents the voltage difference "
        "between two connected electrode locations. "
        "Hover over a waveform to inspect its values."
    )

    montage_fig = go.Figure()

    spacing = 100

    for index, channel in enumerate(selected_channels):

        values = montage[channel]

        offset = index * spacing

        montage_fig.add_trace(
            go.Scattergl(
                x=t,
                y=values + offset,
                mode="lines",
                name=channel,
                line=dict(width=1.5),
                hovertemplate=(
                    "Channel: " + channel +
                    "<br>Time: %{x:.3f} s" +
                    "<br>Amplitude: %{customdata:.2f} µV*"
                    "<extra></extra>"
                ),
                customdata=values
            )
        )

    montage_fig.update_layout(
        template="plotly_dark",
        height=max(400, 100 * len(selected_channels)),
        title="Bipolar EEG Montage — Simulated",
        xaxis_title="Time (seconds)",
        yaxis_title="Vertically separated channel traces",
        hovermode="x unified",
        margin=dict(l=50, r=30, t=65, b=50),
        showlegend=True
    )

    montage_fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(128,128,128,0.15)"
    )

    montage_fig.update_yaxes(
        showticklabels=False,
        zeroline=False
    )

    st.plotly_chart(
        montage_fig,
        use_container_width=True,
        config={"displayModeBar": True}
    )

    # --------------------------------------------------------
    # FREQUENCY BAND DISPLAY
    # --------------------------------------------------------

    st.subheader("04. Brain-Wave Activity")

    st.markdown(
        "These graphs separate one selected montage channel "
        "into different frequency ranges. This makes it easier "
        "to compare how the different frequency components "
        "change over time."
    )

    if show_filtered:

        band_fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.09,
            subplot_titles=[
                "Alpha — 8 to 13 Hz",
                "Beta — 13 to 30 Hz",
                "Gamma — 30 to 45 Hz"
            ]
        )

        bands_to_display = [
            ("Alpha", 8, 13),
            ("Beta", 13, 30),
            ("Gamma", 30, 45)
        ]

        for row, (name, low, high) in enumerate(
            bands_to_display, start=1
        ):

            filtered = filter_signal(
                channel_data,
                low,
                high
            )

            band_fig.add_trace(
                go.Scattergl(
                    x=t,
                    y=filtered,
                    mode="lines",
                    name=name,
                    line=dict(
                        color=BAND_COLORS[name],
                        width=1.6
                    ),
                    hovertemplate=(
                        name +
                        "<br>Time: %{x:.3f} s" +
                        "<br>Amplitude: %{y:.2f} µV*" +
                        "<extra></extra>"
                    )
                ),
                row=row,
                col=1
            )

            band_fig.update_yaxes(
                title_text="Amplitude",
                row=row,
                col=1
            )

        band_fig.update_xaxes(
            title_text="Time (seconds)",
            row=3,
            col=1
        )

        band_fig.update_layout(
            template="plotly_dark",
            height=750,
            showlegend=False,
            hovermode="x unified",
            margin=dict(l=40, r=30, t=70, b=40)
        )

        st.plotly_chart(
            band_fig,
            use_container_width=True,
            config={"displayModeBar": True}
        )

    # --------------------------------------------------------
    # NUMERICAL DATA
    # --------------------------------------------------------

    st.subheader("05. Numerical EEG Data")

    st.markdown(
        "The table displays the numerical values used to "
        "construct the waveform visualizations."
    )

    table_data = pd.DataFrame({
        "Time (s)": t
    })

    for channel in selected_channels:
        table_data[channel] = montage[channel]

    with st.expander("View signal measurements"):

        st.dataframe(
            table_data.tail(100),
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # DATA EXPORT
    # --------------------------------------------------------

    csv = table_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download displayed signal data (CSV)",
        data=csv,
        file_name="simulated_eeg_data.csv",
        mime="text/csv"
    )

    st.caption(
        "*All amplitudes are generated simulation values, "
        "not measured biological voltages."
    )


live_eeg_display()


# ============================================================
# 09. LEARNING ABOUT EEG MONTAGES
# ============================================================

st.markdown("---")

st.header("06. Understanding EEG Montages")

st.markdown(
    "An EEG montage is the way electrical signals from "
    "different electrode locations are arranged and compared."
)

with st.expander("The 10–20 Electrode System"):

    st.markdown("""
    The 10–20 system is a standardized way of describing
    electrode positions on the scalp.

    Common labels include:

    - F: Frontal region
    - T: Temporal region
    - C: Central region
    - P: Parietal region
    - O: Occipital region

    The letters and numbers identify approximate electrode
    positions. Odd numbers generally indicate the left
    hemisphere, even numbers the right, and Z indicates
    the midline.
    """)

with st.expander("Bipolar Montage"):

    st.markdown("""
    A bipolar montage compares the voltage at one electrode
    with the voltage at a neighboring electrode.

    For example:

    Fp1 - F7

    This means the signal at F7 is subtracted from the
    signal at Fp1.

    Each tracing therefore represents a difference between
    two electrode signals, rather than one electrode alone.
    """)

with st.expander("Frequency Filtering"):

    st.markdown("""
    Filtering separates a signal into selected frequency
    ranges.

    For example, an Alpha filter keeps activity between
    8 and 13 Hz while reducing activity outside that range.

    This helps researchers examine different components
    of a complex EEG recording.
    """)


# ============================================================
# 10. DATA INTERPRETATION
# ============================================================

st.markdown("---")

st.header("07. How to Read the Dashboard")

st.markdown("""
**Time axis:** Shows how the signal changes throughout
the displayed recording window.

**Amplitude:** Shows the strength of the displayed
voltage-like signal.

**Frequency:** Describes how quickly a waveform repeats
and is measured in Hertz (Hz).

**Montage channels:** Show differences between pairs
of electrode locations.

**Filtered signals:** Show selected frequency components
after mathematical processing.

**RMS activity:** Provides a numerical summary of the
signal's amplitude over the selected window.
""")

st.warning(
    "Frequency-band activity is not a direct measurement "
    "of consciousness, attention, emotions, or thoughts. "
    "Real EEG interpretation requires actual recordings "
    "and additional scientific context."
)


# ============================================================
# 11. FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "EEG Montages — Live EEG Measurement | "
    "Educational Python project | "
    "Synthetic signal demonstration"
)

st.caption(
    "Built using Python, NumPy, Pandas, SciPy, "
    "Plotly, and Streamlit."
)
