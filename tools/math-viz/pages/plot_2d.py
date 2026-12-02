import streamlit as st
import numpy as np
import sympy as sp
from sympy import symbols, parse_expr
import matplotlib.pyplot as plt

from utils.common import parse_expression, add_to_history, get_predefined_expressions, get_recommended_range
from utils.visualization import plot_2d_function, plot_parametric_curve, plot_polar_curve

def render_plot_2d_page():
    """Render the 2D plotting page"""
    st.header("2D Function Plotting")
    
    # Add custom CSS to scale all pyplot outputs to 50%
    st.markdown("""
    <style>
    .element-container div.stPlot {
        transform: scale(0.5);
        transform-origin: center center;
        margin: auto;
    }
    div[data-testid="stImage"] {
        display: flex;
        justify-content: center;
        max-width: 50%;
        margin: auto;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Create tabs for different 2D plotting options
    tabs = st.tabs(["Standard Function", "Parametric Curve", "Polar Curve"])
    
    # ---- Tab 1: Standard Function ----
    with tabs[0]:
        render_standard_function_tab()
    
    # ---- Tab 2: Parametric Curve ----
    with tabs[1]:
        render_parametric_curve_tab()
    
    # ---- Tab 3: Polar Curve ----
    with tabs[2]:
        render_polar_curve_tab()

def render_standard_function_tab():
    """Render the standard function plotting tab"""
    st.subheader("Standard Function Plot: y = f(x)")
    
    # Initialize default selection if it's first load
    if "selected_function" not in st.session_state:
        st.session_state.selected_function = "Quadratic Function"
        st.session_state.expression_2d = "x^2 + 2*x + 1"
    
    # Function input and selection in the same row
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Manual expression input
        expr_input = st.text_input(
            "Enter a function of x:",
            value=get_current_function_expression(),
            key="expression_2d_input",
            on_change=lambda: setattr(st.session_state, "auto_render", True)
        )
    
    with col2:
        # Get predefined expressions for high school and college math
        categories = ["high_school", "college"]
        all_predefined = {}
        
        for cat in categories:
            cat_expressions = get_predefined_expressions(cat)
            all_predefined.update(cat_expressions)
        
        if all_predefined:
            selected_expr = st.selectbox(
                "Select a function:",
                list(all_predefined.keys()),
                key="selected_function",
                on_change=lambda: update_function_selection(all_predefined)
            )
            
            # Update expression immediately when selection changes is now handled by on_change callback
    
    # Parse the expression
    x = symbols('x')
    expr_input = st.session_state.get("expression_2d_input", "sin(x)")
    expr, success, error_msg = parse_expression(expr_input, [x])
    
    if not success:
        st.error(error_msg)
        return
    
    # Plot settings (collapsed by default)
    with st.expander("Plot Settings", expanded=False):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_min = st.number_input("x min", value=st.session_state.get("x_min_2d", -10.0), key="x_min_2d")
        with col2:
            x_max = st.number_input("x max", value=st.session_state.get("x_max_2d", 10.0), key="x_max_2d")
        with col3:
            color = st.color_picker("Line color", "#1f77b4")
        
        # Additional settings
        col1, col2 = st.columns(2)
        with col1:
            title = st.text_input("Plot title", "Function Plot")
            xlabel = st.text_input("X-axis label", "x")
        with col2:
            grid = st.checkbox("Show grid", True, key="grid_standard")
            ylabel = st.text_input("Y-axis label", "f(x)")
            auto_range = st.checkbox("Auto-adjust range", True, key="auto_range", 
                                help="Automatically adjust x and y range based on function type")
        
        # Figure size settings
        st.write("Figure Size")
        col1, col2 = st.columns(2)
        with col1:
            fig_width = st.slider("Width", min_value=4, max_value=12, value=st.session_state.get("fig_width_2d", 10), key="fig_width_2d")
        with col2:
            fig_height = st.slider("Height", min_value=2, max_value=8, value=st.session_state.get("fig_height_2d", 6), key="fig_height_2d")
        
        # Advanced options section
        debug_mode = st.checkbox("Debug Mode", False, key="debug_mode_standard", help="Enable detailed error messages and debugging information")
        
        # Manual render button (only needed when changing plot settings)
        if st.button("Apply Settings", key="apply_settings_standard"):
            st.session_state.manual_render = True
    
    # Auto-render or manual render logic
    should_render = (
        "auto_render" in st.session_state and st.session_state.auto_render or
        "manual_render" in st.session_state and st.session_state.manual_render
    )
    
    # Reset render flags
    if "auto_render" in st.session_state:
        st.session_state.auto_render = False
    if "manual_render" in st.session_state:
        st.session_state.manual_render = False
    
    # Always render on first load
    if "first_load" not in st.session_state:
        should_render = True
        st.session_state.first_load = False
    
    # Generate and display the plot
    if should_render:
        if x_min >= x_max:
            st.error("x_min must be less than x_max")
        else:
            # Add expression to history when rendering plot
            add_to_history(expr_input)
            
            try:
                # Create the plot
                fig = plot_2d_function(
                    expr, x, (x_min, x_max),
                    title=title,
                    xlabel=xlabel,
                    ylabel=ylabel,
                    color=color,
                    grid=grid,
                    debug=debug_mode,
                    fig_width=fig_width,
                    fig_height=fig_height
                )
                
                if fig:
                    st.pyplot(fig, width='stretch')
                    
                    # Display the expression
                    st.markdown("###### Expression")
                    st.latex(sp.latex(expr))
            except Exception as e:
                st.error(f"Error rendering plot: {e}")

def render_parametric_curve_tab():
    """Render the parametric curve plotting tab"""
    st.subheader("Parametric Curve: x = f(t), y = g(t)")
    
    # Expression input section - more compact layout
    col1, col2, col3 = st.columns([1.5, 1.5, 1])
    
    with col1:
        # X function input
        x_expr_input = st.text_input(
            "Enter x(t):",
            value=get_current_parametric_x_expression(),
            key="x_parametric_input",
            on_change=lambda: setattr(st.session_state, "auto_render_param", True)
        )
    
    with col2:
        # Y function input
        y_expr_input = st.text_input(
            "Enter y(t):",
            value=get_current_parametric_y_expression(),
            key="y_parametric_input",
            on_change=lambda: setattr(st.session_state, "auto_render_param", True)
        )
    
    with col3:
        # Function library selection
        parametric_expressions = get_predefined_expressions("parametric")
        
        if parametric_expressions:
            selected_expr = st.selectbox(
                "Select a curve:",
                list(parametric_expressions.keys()),
                key="selected_parametric_curve",
                on_change=lambda: update_parametric_curve_selection(parametric_expressions)
            )
            
            # Set the selected predefined expression automatically is now handled by on_change callback
    
    # Parse expressions
    t = symbols('t')
    x_expr_input = st.session_state.get("x_parametric_input", "cos(t)")
    y_expr_input = st.session_state.get("y_parametric_input", "sin(t)")
    
    x_expr, x_success, x_error = parse_expression(x_expr_input, [t])
    y_expr, y_success, y_error = parse_expression(y_expr_input, [t])
    
    if not x_success:
        st.error(f"Error in x(t): {x_error}")
        return
    
    if not y_success:
        st.error(f"Error in y(t): {y_error}")
        return
    
    # Save to session state
    st.session_state.x_parametric = x_expr_input
    st.session_state.y_parametric = y_expr_input
    
    # Plot settings (collapsed by default)
    with st.expander("Plot Settings", expanded=False):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            t_min = st.number_input("t min", value=st.session_state.get("t_min_param", 0.0), key="t_min_param")
        with col2:
            t_max = st.number_input("t max", value=st.session_state.get("t_max_param", 2*np.pi), key="t_max_param")
        with col3:
            color = st.color_picker("Curve color", "#ff7f0e", key="color_param")
        
        # Additional settings
        col1, col2 = st.columns(2)
        with col1:
            title = st.text_input("Plot title", "Parametric Curve", key="title_param")
            xlabel = st.text_input("X-axis label", "x", key="xlabel_param")
        with col2:
            grid = st.checkbox("Show grid", True, key="grid_param")
            ylabel = st.text_input("Y-axis label", "y", key="ylabel_param")
            auto_range_param = st.checkbox("Auto-adjust range", True, key="auto_range_param", 
                                        help="Automatically adjust parameter range based on curve type")
        
        # Figure size settings
        st.write("Figure Size")
        col1, col2 = st.columns(2)
        with col1:
            fig_width = st.slider("Width", min_value=4, max_value=12, value=st.session_state.get("fig_width_param", 10), key="fig_width_param")
        with col2:
            fig_height = st.slider("Height", min_value=2, max_value=8, value=st.session_state.get("fig_height_param", 6), key="fig_height_param")
        
        # Advanced options
        debug_mode = st.checkbox("Debug Mode (Parametric)", False, help="Enable detailed error messages and debugging information")
        
        # Manual render button (only needed when changing plot settings)
        if st.button("Apply Settings", key="apply_settings_param"):
            st.session_state.manual_render_param = True
    
    # Auto-render or manual render logic
    should_render = (
        "auto_render_param" in st.session_state and st.session_state.auto_render_param or
        "manual_render_param" in st.session_state and st.session_state.manual_render_param
    )
    
    # Reset render flags
    if "auto_render_param" in st.session_state:
        st.session_state.auto_render_param = False
    if "manual_render_param" in st.session_state:
        st.session_state.manual_render_param = False
    
    # Always render on first load
    if "first_load_param" not in st.session_state:
        should_render = True
        st.session_state.first_load_param = False
    
    # Generate and display the plot
    if should_render:
        # Validation
        if t_min >= t_max:
            st.error("t_min must be less than t_max")
            return
        
        # Add to history when rendering
        add_to_history(f"x(t) = {x_expr_input}, y(t) = {y_expr_input}")
        
        try:
            # Create the plot
            fig = plot_parametric_curve(
                x_expr, y_expr, t, (t_min, t_max),
                title=title,
                xlabel=xlabel,
                ylabel=ylabel,
                color=color,
                grid=grid,
                debug=debug_mode,
                fig_width=fig_width,
                fig_height=fig_height
            )
            
            if fig:
                st.pyplot(fig, width='stretch')
                
                # Display the expressions
                st.markdown("###### Expressions")
                st.latex(f"x(t) = {sp.latex(x_expr)}")
                st.latex(f"y(t) = {sp.latex(y_expr)}")
        except Exception as e:
            st.error(f"Error rendering plot: {e}")

def render_polar_curve_tab():
    """Render the polar curve plotting tab"""
    st.subheader("Polar Curve: r = f(θ)")
    
    # Expression input section - more compact layout
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Expression input
        r_expr_input = st.text_input(
            "Enter r(θ):",
            value=get_current_polar_expression(),
            key="r_polar_input",
            on_change=lambda: setattr(st.session_state, "auto_render_polar", True)
        )
    
    with col2:
        # Function library selection
        polar_expressions = get_predefined_expressions("polar")
        
        if polar_expressions:
            selected_expr = st.selectbox(
                "Select a curve:",
                list(polar_expressions.keys()),
                key="selected_polar_curve",
                on_change=lambda: update_polar_curve_selection(polar_expressions)
            )
            
            # Set the selected predefined expression automatically is now handled by on_change callback
    
    # Parse expression
    theta = symbols('theta')
    r_expr_input = st.session_state.get("r_polar_input", "1 + cos(theta)")
    r_expr, success, error = parse_expression(r_expr_input, [theta])
    
    if not success:
        st.error(error)
        return
    
    # Save to session state
    st.session_state.r_polar = r_expr_input
    
    # Plot settings (collapsed by default)
    with st.expander("Plot Settings", expanded=False):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            theta_min = st.number_input("θ min", value=st.session_state.get("theta_min_polar", 0.0), key="theta_min_polar")
        with col2:
            theta_max = st.number_input("θ max", value=st.session_state.get("theta_max_polar", 2*np.pi), key="theta_max_polar")
        with col3:
            color = st.color_picker("Curve color", "#2ca02c", key="color_polar")
        
        # Additional settings
        col1, col2 = st.columns(2)
        with col1:
            title = st.text_input("Plot title", "Polar Curve", key="title_polar")
        with col2:
            grid = st.checkbox("Show polar grid", True, key="grid_polar")
            auto_range_polar = st.checkbox("Auto-adjust range", True, key="auto_range_polar", 
                                         help="Automatically adjust parameter range based on curve type")
        
        # Figure size settings (polar plot uses a single size value for square shape)
        st.write("Figure Size")
        fig_size = st.slider("Size", min_value=3, max_value=10, value=st.session_state.get("fig_size_polar", 8), key="fig_size_polar")
        
        # Advanced options
        debug_mode = st.checkbox("Debug Mode (Polar)", False, help="Enable detailed error messages and debugging information")
        
        # Manual render button (only needed when changing plot settings)
        if st.button("Apply Settings", key="apply_settings_polar"):
            st.session_state.manual_render_polar = True
    
    # Auto-render or manual render logic
    should_render = (
        "auto_render_polar" in st.session_state and st.session_state.auto_render_polar or
        "manual_render_polar" in st.session_state and st.session_state.manual_render_polar
    )
    
    # Reset render flags
    if "auto_render_polar" in st.session_state:
        st.session_state.auto_render_polar = False
    if "manual_render_polar" in st.session_state:
        st.session_state.manual_render_polar = False
    
    # Always render on first load
    if "first_load_polar" not in st.session_state:
        should_render = True
        st.session_state.first_load_polar = False
    
    # Generate and display the plot
    if should_render:
        # Validation
        if theta_min >= theta_max:
            st.error("θ_min must be less than θ_max")
            return
        
        # Add to history when rendering
        add_to_history(f"r(θ) = {r_expr_input}")
        
        try:
            # Create the plot
            fig = plot_polar_curve(
                r_expr, theta, (theta_min, theta_max),
                title=title,
                color=color,
                grid=grid,
                debug=debug_mode,
                fig_size=fig_size
            )
            
            if fig:
                st.pyplot(fig, width='stretch')
                
                # Display the expression
                st.markdown("###### Expression")
                st.latex(f"r(\\theta) = {sp.latex(r_expr)}")
        except Exception as e:
            st.error(f"Error rendering plot: {e}")

def update_function_selection(predefined_expressions):
    """Update the function expression and mark for auto-rendering after selection"""
    selected = st.session_state.get("selected_function", "")
    if selected in predefined_expressions:
        # Only update internal state variable, not UI input
        st.session_state.expression_2d = predefined_expressions[selected]
        # Set auto-render flag
        st.session_state.auto_render = True
        
        # Get recommended range - get the first tuple for x range
        x_range, _ = get_recommended_range(selected)
        x_min, x_max = x_range
        
        # Update range values in session state
        st.session_state.x_min_2d = x_min
        st.session_state.x_max_2d = x_max

def get_current_function_expression():
    """Get the currently selected function expression"""
    if "expression_2d" in st.session_state:
        return st.session_state.expression_2d
    return "x^2 + 2*x + 1"  # Default expression to match the Quadratic Function option

def update_parametric_curve_selection(parametric_expressions):
    """Update the parametric curve expressions and mark for auto-rendering after selection"""
    if "selected_parametric_curve" in st.session_state and st.session_state.selected_parametric_curve in parametric_expressions:
        selected_parametric = parametric_expressions[st.session_state.selected_parametric_curve]
        st.session_state.x_parametric = selected_parametric["x"]
        st.session_state.y_parametric = selected_parametric["y"]
        
        # Set auto-render flag
        st.session_state.auto_render_param = True
        
        # Get recommended range for parametric curves
        ranges = get_recommended_range(st.session_state.selected_parametric_curve, "parametric")
        t_range, _ = ranges
        t_min_rec, t_max_rec = t_range
        
        # Update range values in session state
        if "t_min_param" not in st.session_state or st.session_state.get("auto_range_param", True):
            st.session_state.t_min_param = t_min_rec
        if "t_max_param" not in st.session_state or st.session_state.get("auto_range_param", True):
            st.session_state.t_max_param = t_max_rec

def update_polar_curve_selection(polar_expressions):
    """Update the polar curve expressions and mark for auto-rendering after selection"""
    if "selected_polar_curve" in st.session_state and st.session_state.selected_polar_curve in polar_expressions:
        st.session_state.r_polar = polar_expressions[st.session_state.selected_polar_curve]
        
        # Set auto-render flag
        st.session_state.auto_render_polar = True
        
        # Get recommended range for polar curves
        ranges = get_recommended_range(st.session_state.selected_polar_curve, "polar")
        theta_range, _ = ranges
        theta_min_rec, theta_max_rec = theta_range
        
        # Update range values in session state
        if "theta_min_polar" not in st.session_state or st.session_state.get("auto_range_polar", True):
            st.session_state.theta_min_polar = theta_min_rec
        if "theta_max_polar" not in st.session_state or st.session_state.get("auto_range_polar", True):
            st.session_state.theta_max_polar = theta_max_rec

def get_current_parametric_x_expression():
    """Get the currently selected parametric curve x expression"""
    return st.session_state.get("x_parametric", "cos(t)")

def get_current_parametric_y_expression():
    """Get the currently selected parametric curve y expression"""
    return st.session_state.get("y_parametric", "sin(t)")

def get_current_polar_expression():
    """Get the currently selected polar curve expression"""
    return st.session_state.get("r_polar", "1 + cos(theta)") 