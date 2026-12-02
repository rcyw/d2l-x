import streamlit as st
import numpy as np
import sympy as sp
from sympy import symbols, parse_expr
import plotly.graph_objects as go

from utils.common import parse_expression, add_to_history, get_predefined_expressions, get_recommended_range
from utils.visualization import plot_3d_function

def render_plot_3d_page():
    """Render the 3D plotting page"""
    st.header("3D Function Plotting")
    
    # Create tabs for different 3D plotting options
    tabs = st.tabs(["Surface Plot", "Parametric Surface"])
    
    # ---- Tab 1: Surface Plot ----
    with tabs[0]:
        render_surface_plot_tab()
    
    # ---- Tab 2: Parametric Surface ----
    with tabs[1]:
        render_parametric_surface_tab()

def render_surface_plot_tab():
    """Render the surface plot tab for z = f(x,y)"""
    st.subheader("Surface Plot: z = f(x,y)")
    
    # Expression input section - more compact layout
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        # Expression input
        expr_input = st.text_input(
            "Enter a function of x and y:",
            value=get_current_surface_expression(),
            key="expression_3d_input",
            on_change=lambda: setattr(st.session_state, "auto_render_3d", True)
        )
    
    with col2:
        # Category selection
        category = st.selectbox(
            "Select category:",
            ["high_school", "college", "ml"],
            format_func=lambda x: {
                "high_school": "High School Math",
                "college": "College Math",
                "ml": "Machine Learning"
            }.get(x, x),
            key="3d_category",
            on_change=lambda: reset_surface_function_selection()
        )
    
    with col3:
        # Custom functions for 3D
        surface_examples = get_surface_examples()
        
        # Get examples for the selected category
        examples = surface_examples.get(category, {})
        
        if examples:
            selected_expr = st.selectbox(
                "Select a function:",
                list(examples.keys()),
                key="selected_function_3d",
                on_change=lambda: update_surface_selection(examples)
            )
            
            # Update expression immediately when selection changes is now handled by on_change callback
    
    # Parse expression
    x, y = symbols('x y')
    expr_input = st.session_state.get("expression_3d_input", "x^2 + y^2")
    expr, success, error_msg = parse_expression(expr_input, [x, y])
    
    if not success:
        st.error(error_msg)
        return
    
    # Get recommended range for the current function/category
    function_name = st.session_state.get("selected_function_3d", "")
    current_category = st.session_state.get("3d_category", "high_school")
    recommended_x_range, recommended_y_range = get_recommended_range(function_name, current_category)
    
    # Plot settings (collapsed by default)
    with st.expander("Plot Settings", expanded=False):
        # Range settings
        st.markdown("### Range Settings")
        
        # Show recommended range if available
        if function_name:
            st.info(f"Recommended range for '{function_name}': x=[{recommended_x_range[0]}, {recommended_x_range[1]}], y=[{recommended_y_range[0]}, {recommended_y_range[1]}]")
        
        col1, col2 = st.columns(2)
        
        with col1:
            x_min = st.number_input("x min", value=recommended_x_range[0], key="x_min_3d")
            x_max = st.number_input("x max", value=recommended_x_range[1], key="x_max_3d")
        
        with col2:
            y_min = st.number_input("y min", value=recommended_y_range[0], key="y_min_3d")
            y_max = st.number_input("y max", value=recommended_y_range[1], key="y_max_3d")
        
        # Visualization settings
        st.markdown("### Visualization Settings")
        col1, col2 = st.columns(2)
        
        with col1:
            colorscale = st.selectbox(
                "Color scale",
                ["Viridis", "Plasma", "Inferno", "Magma", "Cividis", "Rainbow"],
                key="colorscale_3d"
            )
            show_contours = st.checkbox("Show contours", value=True, key="show_contours_3d")
        
        with col2:
            points = st.slider("Resolution", min_value=20, max_value=100, value=50, step=10, key="points_3d")
            opacity = st.slider("Surface opacity", min_value=0.0, max_value=1.0, value=0.8, step=0.1, key="opacity_3d")
        
        # Advanced settings
        st.markdown("### Advanced Settings")
        debug_mode = st.checkbox("Debug Mode", value=False, key="debug_mode_3d", 
                               help="Display detailed debugging information, including expression parsing, function evaluation, and error messages")
        
        # Manual render button
        if st.button("Apply Settings", key="apply_settings_3d"):
            st.session_state.manual_render_3d = True
    
    # Auto-render or manual render logic
    should_render = (
        "auto_render_3d" in st.session_state and st.session_state.auto_render_3d or
        "manual_render_3d" in st.session_state and st.session_state.manual_render_3d
    )
    
    # Reset render flags
    if "auto_render_3d" in st.session_state:
        st.session_state.auto_render_3d = False
    if "manual_render_3d" in st.session_state:
        st.session_state.manual_render_3d = False
    
    # Always render on first load
    if "first_load_3d" not in st.session_state:
        should_render = True
        st.session_state.first_load_3d = False
    
    # Generate and display the plot
    if should_render:
        if x_min >= x_max or y_min >= y_max:
            st.error("Min values must be less than max values")
        else:
            # Add to history when rendering
            add_to_history(expr_input)
            
            try:
                # Create the plot
                fig = plot_3d_function(
                    expr, [x, y], (x_min, x_max), (y_min, y_max),
                    colorscale=colorscale.lower(),
                    points=points,
                    show_contours=show_contours,
                    opacity=opacity,
                    debug=st.session_state.get("debug_mode_3d", False)
                )
                
                if fig:
                    # Show plot
                    st.plotly_chart(fig, width='stretch')
                    
                    # Show expression
                    st.markdown("###### Expression")
                    st.latex(f"z = {sp.latex(expr)}")
            except Exception as e:
                error_msg = f"Error generating surface plot: {str(e)}"
                if st.session_state.get("debug_mode_3d", False):
                    import traceback
                    error_details = traceback.format_exc()
                    st.error(f"{error_msg}\n\n```\n{error_details}\n```")
                else:
                    st.error(error_msg)

def render_parametric_surface_tab():
    """Render the parametric surface plotting tab"""
    st.subheader("Parametric Surface: x = f(u,v), y = g(u,v), z = h(u,v)")
    
    # Expression input section - more compact layout
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Expressions input
        x_expr_input = st.text_input(
            "Enter x(u,v):",
            value=get_current_parametric_surface_x_expression(),
            key="x_parametric_3d_input",
            on_change=lambda: setattr(st.session_state, "auto_render_param_3d", True)
        )
        
        y_expr_input = st.text_input(
            "Enter y(u,v):",
            value=get_current_parametric_surface_y_expression(),
            key="y_parametric_3d_input",
            on_change=lambda: setattr(st.session_state, "auto_render_param_3d", True)
        )
        
        z_expr_input = st.text_input(
            "Enter z(u,v):",
            value=get_current_parametric_surface_z_expression(),
            key="z_parametric_3d_input",
            on_change=lambda: setattr(st.session_state, "auto_render_param_3d", True)
        )
    
    with col2:
        # Parametric surface library selection
        
        parametric_surfaces = {
            "Sphere": {"x": "cos(u) * sin(v)", "y": "sin(u) * sin(v)", "z": "cos(v)"},
            "Torus": {"x": "(3 + cos(v)) * cos(u)", "y": "(3 + cos(v)) * sin(u)", "z": "sin(v)"},
            "Möbius Strip": {"x": "cos(u) * (2 + v/2 * cos(u/2))", "y": "sin(u) * (2 + v/2 * cos(u/2))", "z": "v/2 * sin(u/2)"},
            "Klein Bottle": {"x": "(2 + cos(u/2) * sin(v) - sin(u/2) * sin(2*v)) * cos(u)", 
                         "y": "(2 + cos(u/2) * sin(v) - sin(u/2) * sin(2*v)) * sin(u)", 
                         "z": "sin(u/2) * sin(v) + cos(u/2) * sin(2*v)"}
        }
        
        selected_surface = st.selectbox(
            "Select a surface:",
            list(parametric_surfaces.keys()),
            key="selected_parametric_surface",
            on_change=lambda: update_parametric_surface_selection(parametric_surfaces)
        )
        
        # Update expressions when selection changes
        if "selected_parametric_surface" in st.session_state and st.session_state.selected_parametric_surface in parametric_surfaces:
            surface = parametric_surfaces[st.session_state.selected_parametric_surface]
            st.session_state.x_parametric_3d = surface["x"]
            st.session_state.y_parametric_3d = surface["y"]
            st.session_state.z_parametric_3d = surface["z"]
    
    # Parse expressions
    u, v = symbols('u v')
    
    # Get the expressions from session state
    x_expr_input = st.session_state.get("x_parametric_3d_input", "cos(u) * sin(v)")
    y_expr_input = st.session_state.get("y_parametric_3d_input", "sin(u) * sin(v)")
    z_expr_input = st.session_state.get("z_parametric_3d_input", "cos(v)")
    
    x_expr, x_success, x_error = parse_expression(x_expr_input, [u, v])
    y_expr, y_success, y_error = parse_expression(y_expr_input, [u, v])
    z_expr, z_success, z_error = parse_expression(z_expr_input, [u, v])
    
    if not x_success:
        st.error(f"Error in x(u,v): {x_error}")
        return
    
    if not y_success:
        st.error(f"Error in y(u,v): {y_error}")
        return
    
    if not z_success:
        st.error(f"Error in z(u,v): {z_error}")
        return
    
    # Save to session state
    st.session_state.x_parametric_3d = x_expr_input
    st.session_state.y_parametric_3d = y_expr_input
    st.session_state.z_parametric_3d = z_expr_input
    
    # Plot settings (collapsed by default)
    with st.expander("Plot Settings", expanded=False):
        # Parameter ranges
        st.markdown("### Parameter Ranges")
        col1, col2 = st.columns(2)
        
        with col1:
            u_min = st.number_input("u min", value=0.0, key="u_min_param_3d")
            u_max = st.number_input("u max", value=2*np.pi, key="u_max_param_3d")
        
        with col2:
            v_min = st.number_input("v min", value=0.0, key="v_min_param_3d")
            v_max = st.number_input("v max", value=np.pi, key="v_max_param_3d")
        
        # Visualization settings
        st.markdown("### Visualization Settings")
        col1, col2 = st.columns(2)
        
        with col1:
            colorscale = st.selectbox(
                "Color scale",
                ["Viridis", "Plasma", "Inferno", "Magma", "Cividis", "Rainbow"],
                key="colorscale_param_3d"
            )
            show_edges = st.checkbox("Show edges", value=True, key="show_edges_param_3d")
        
        with col2:
            points_u = st.slider("U Resolution", min_value=10, max_value=50, value=25, step=5, key="points_u_param_3d")
            points_v = st.slider("V Resolution", min_value=10, max_value=50, value=25, step=5, key="points_v_param_3d")
            opacity = st.slider("Surface opacity", min_value=0.0, max_value=1.0, value=0.8, step=0.1, key="opacity_param_3d")
        
        # Advanced settings
        st.markdown("### Advanced Settings")
        debug_mode = st.checkbox("Debug Mode", value=False, key="debug_mode_param_3d", 
                              help="Display detailed debugging information, including expression parsing, function evaluation, and error messages")
        
        # Manual render button
        if st.button("Apply Settings", key="apply_settings_param_3d"):
            st.session_state.manual_render_param_3d = True
    
    # Auto-render or manual render logic
    should_render = (
        "auto_render_param_3d" in st.session_state and st.session_state.auto_render_param_3d or
        "manual_render_param_3d" in st.session_state and st.session_state.manual_render_param_3d
    )
    
    # Reset render flags
    if "auto_render_param_3d" in st.session_state:
        st.session_state.auto_render_param_3d = False
    if "manual_render_param_3d" in st.session_state:
        st.session_state.manual_render_param_3d = False
    
    # Always render on first load
    if "first_load_param_3d" not in st.session_state:
        should_render = True
        st.session_state.first_load_param_3d = False
    
    # Generate and display the plot
    if should_render:
        # Validation
        if u_min >= u_max or v_min >= v_max:
            st.error("Min values must be less than max values")
            return
        
        try:
            # Add to history when rendering
            add_to_history(f"Parametric Surface: x={x_expr_input}, y={y_expr_input}, z={z_expr_input}")
            
            # Create meshgrid for parameters
            u_range = np.linspace(u_min, u_max, points_u)
            v_range = np.linspace(v_min, v_max, points_v)
            u_grid, v_grid = np.meshgrid(u_range, v_range)
            
            # Create callable functions
            x_func = sp.lambdify([u, v], x_expr, "numpy")
            y_func = sp.lambdify([u, v], y_expr, "numpy")
            z_func = sp.lambdify([u, v], z_expr, "numpy")
            
            # Evaluate functions on the grid
            x_vals = x_func(u_grid, v_grid)
            y_vals = y_func(u_grid, v_grid)
            z_vals = z_func(u_grid, v_grid)
            
            # Create the 3D surface plot
            fig = go.Figure(data=[go.Surface(
                x=x_vals, y=y_vals, z=z_vals,
                colorscale=colorscale.lower(),
                opacity=opacity,
                showscale=False
            )])
            
            # Update layout
            fig.update_layout(
                scene=dict(
                    xaxis_title="X",
                    yaxis_title="Y",
                    zaxis_title="Z",
                    aspectmode='data'
                ),
                autosize=True,
                margin=dict(l=10, r=10, b=10, t=30),
                scene_camera=dict(
                    up=dict(x=0, y=0, z=1),
                    center=dict(x=0, y=0, z=0),
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            )
            
            # Display the plot
            st.plotly_chart(fig, width='stretch')
            
            # Display the expressions
            st.markdown("###### Expressions")
            st.latex(f"x(u,v) = {sp.latex(x_expr)}")
            st.latex(f"y(u,v) = {sp.latex(y_expr)}")
            st.latex(f"z(u,v) = {sp.latex(z_expr)}")
            
        except Exception as e:
            error_msg = f"Error generating parametric surface: {str(e)}"
            if st.session_state.get("debug_mode_param_3d", False):
                import traceback
                error_details = traceback.format_exc()
                st.error(f"{error_msg}\n\n```\n{error_details}\n```")
            else:
                st.error(error_msg)

def update_surface_selection(examples):
    """Update the surface expression and mark it for auto-rendering after selection"""
    selected = st.session_state.get("selected_function_3d", "")
    if selected in examples:
        # Make the expression input field show the new expression on next render
        st.session_state.expression_3d = examples[selected]
        # Set auto-render flag
        st.session_state.auto_render_3d = True

def get_current_surface_expression():
    """Get the currently selected surface expression"""
    return st.session_state.get("expression_3d", "x^2 + y^2")

def update_parametric_surface_selection(parametric_surfaces):
    """Update the parametric surface expressions and mark for auto-rendering after selection"""
    selected = st.session_state.get("selected_parametric_surface", "")
    if selected in parametric_surfaces:
        surface = parametric_surfaces[selected]
        st.session_state.x_parametric_3d_input = surface["x"]
        st.session_state.y_parametric_3d_input = surface["y"]
        st.session_state.z_parametric_3d_input = surface["z"]
        # Set auto-render flag
        st.session_state.auto_render_param_3d = True

def get_current_parametric_surface_x_expression():
    """Get the currently selected parametric surface x expression"""
    return st.session_state.get("x_parametric_3d_input", "cos(u) * sin(v)")

def get_current_parametric_surface_y_expression():
    """Get the currently selected parametric surface y expression"""
    return st.session_state.get("y_parametric_3d_input", "sin(u) * sin(v)")

def get_current_parametric_surface_z_expression():
    """Get the currently selected parametric surface z expression"""
    return st.session_state.get("z_parametric_3d_input", "cos(v)")

def reset_surface_function_selection():
    """When the category changes, reset the 3D surface function selection and trigger update"""
    # When the category changes, need to reselect the function
    if "selected_function_3d" in st.session_state:
        # Clear the current selected function
        st.session_state.pop("selected_function_3d", None)
        # Get the first function of the new category
        category = st.session_state.get("3d_category", "high_school")
        surface_examples = get_surface_examples()
        examples = surface_examples.get(category, {})
        if examples:
            # Set to the first function of the new category
            first_function = list(examples.keys())[0]
            st.session_state.expression_3d = examples[first_function]
            # Set auto-render flag
            st.session_state.auto_render_3d = True

def get_surface_examples():
    """Get all 3D surface examples"""
    return {
        "high_school": {
            "Paraboloid": "x^2 + y^2",
            "Sine Surface": "sin(x) + sin(y)",
            "Cone": "sqrt(x^2 + y^2)",
            "Ripple": "sin(sqrt(x^2 + y^2))"
        },
        "college": {
            "Saddle": "x^2 - y^2",
            "Sombrero": "sin(sqrt(x^2 + y^2))/sqrt(x^2 + y^2)",
            "Wave": "sin(x)*cos(y)",
            "Multi-wave": "sin(3*x)*cos(2*y)"
        },
        "ml": {
            # Bivariate Gaussian function (bell-shaped surface)
            "Gaussian Surface": "Gaussian_Surface",
            
            # Optimization functions
            "Rosenbrock": "(1-x)^2 + 100*(y-x^2)^2",
            "Himmelblau": "(x^2 + y - 11)^2 + (x + y^2 - 7)^2",
            
            # Loss functions
            "Cross-Entropy": "Cross-Entropy",
            "MSE Loss": "(x - 0.5)^2 + (y - 0.5)^2",
            "L1 Loss": "Abs(x-0.5) + Abs(y-0.5)",
            
            # Activation functions
            "ReLU Surface": "Max(0, x) + Max(0, y)",
            "Sigmoid Surface": "Bivariate_Sigmoid",
            
            # Test function
            "Beale Function": "(1.5 - x + x*y)^2 + (2.25 - x + x*y^2)^2 + (2.625 - x + x*y^3)^2"
        }
    } 