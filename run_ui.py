"""Launch the Streamlit frontend.

Run:  streamlit run run_ui.py
     (or: streamlit run ui/app.py)
"""

if __name__ == "__main__":
    import sys
    sys.argv = ["streamlit", "run", "ui/app.py"]
    from streamlit.web import cli as stcli
    stcli.main()
