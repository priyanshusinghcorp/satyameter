from pathlib import Path
import tomllib


def test_streamlit_config_keeps_theme_menu_and_switchable_themes():
    config_path = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))

    assert config["client"]["toolbarMode"] == "auto"
    assert config["theme"]["base"] == "light"
    assert config["theme"]["light"]["primaryColor"] == "#A56A43"
    assert config["theme"]["dark"]["primaryColor"] == "#D2A27B"
    assert config["theme"]["light"]["backgroundColor"] == "#F7F8FA"
    assert config["theme"]["light"]["textColor"] == "#252A31"
    assert config["theme"]["light"]["backgroundColor"] != config["theme"]["dark"]["backgroundColor"]
    assert "#2867A5" not in config_path.read_text(encoding="utf-8")
    assert "#69B4F0" not in config_path.read_text(encoding="utf-8")
    assert "#228B22" not in config_path.read_text(encoding="utf-8")


def test_requirements_pin_transformers_and_deberta_tokenizer_support():
    requirements_path = Path(__file__).resolve().parents[1] / "requirements.txt"
    lines = requirements_path.read_text(encoding="utf-8").splitlines()
    requirements = {line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")}

    assert "transformers==4.45.2" in requirements
    assert "sentencepiece==0.2.0" in requirements
    assert "sentence-transformers==3.3.1" in requirements
    assert any("torch-2.5.1%2Bcpu" in line for line in requirements)
    assert "numpy==1.26.4" in requirements
    assert "pyarrow==25.0.1" in requirements
    assert "pandas==2.3.3" in requirements

    setup_script = (requirements_path.parent / "setup_windows.ps1").read_text(encoding="utf-8")
    assert 'torch==2.5.1' in setup_script
    assert "https://download.pytorch.org/whl/cpu" in setup_script


def test_history_view_does_not_use_dataframe_serialization():
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app_source = app_path.read_text(encoding="utf-8")
    assert "st.dataframe(" not in app_source
    assert "Your runs in this session" in app_source
    assert "Check an existing answer" in app_source
    assert "Search live Wikipedia" in app_source
    assert "Trust and verification layer" in app_source
    assert "Reference text" in app_source
    assert "RAG / DeBERTa support" in app_source
    # The Streamlit page reads this value in the submit-button definitions.
    assert app_source.index("requests_remaining =") < app_source.index("ask_clicked = st.button(")
