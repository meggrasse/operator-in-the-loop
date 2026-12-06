import matplotlib as mpl

mpl.use("Agg")

from operator_in_the_loop_ui.app import app

if __name__ == "__main__":
    # debug=True enables hot reload while iterating on the Dash UI.
    app.run(debug=True)
