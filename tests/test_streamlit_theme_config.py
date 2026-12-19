from pathlib import Path
import tomllib


def test_streamlit_config_keeps_theme_menu_and_switchable_themes():
    config_path = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))

    assert config["client"]["toolbarMode"] == "auto"
    assert config["theme"]["base"] == "light"
    assert config["theme"]["light"]["primaryColor"] == "#4054B2"
    assert config["theme"]["dark"]["primaryColor"] == "#8496EE"
    assert config["theme"]["light"]["backgroundColor"] == "#F7F8FA"
    assert config["theme"]["light"]["textColor"] == "#1B1F2A"
    assert config["theme"]["light"]["backgroundColor"] != config["theme"]["dark"]["backgroundColor"]
    source = config_path.read_text(encoding="utf-8")
    for old_green in ("#557A59", "#A4C18A"):
        assert old_green not in source


def test_requirements_pin_transformers_and_deberta_tokenizer_support():
    requirements_path = Path(__file__).resolve().parents[1] / "requirements.txt"
    lines = requirements_path.read_text(encoding="utf-8").splitlines()
    requirements = {line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")}

    assert "transformers==4.45.2" in requirements
    assert "sentencepiece==0.2.0" in requirements
    assert "sentence-transformers==3.3.1" in requirements
    torch_lines = [line for line in requirements if line.startswith("torch")]
    assert any("torch-2.5.1%2Bcpu-cp312" in line for line in torch_lines)
    assert any(line.startswith("torch==2.5.1 ;") for line in torch_lines)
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
    assert "Recent local run history" in app_source
