import streamlit as st
import numpy as np
import sympy as sp
from sympy import symbols, parse_expr, Function, Eq
import matplotlib.pyplot as plt

from utils.common import parse_expression, add_to_history
from utils.calculus import (
    calculate_derivative, plot_derivative,
    calculate_integral, plot_integral,
    calculate_limit, calculate_series_expansion,
    solve_differential_equation
)

def render_calculus_page():
    """Render the calculus page"""
    st.header("Calculus Functions")
    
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
    
    # Configure matplotlib for better LaTeX rendering
    plt.rcParams.update({
        "text.usetex": False,  # We use MathText instead of full LaTeX
        "mathtext.fontset": "dejavusans",  # Use a more widely available font
        "axes.formatter.use_mathtext": True,
        "axes.titlesize": 14,
        "axes.labelsize": 12
    })
    
    # Create tabs for different calculus functions
    tabs = st.tabs([
        "Derivatives", 
        "Integrals", 
        "Limits", 
        "Series Expansion",
        "Differential Equations"
    ])
    
    # ---- Tab 1: Derivatives ----
    with tabs[0]:
        render_derivatives_tab()
    
    # ---- Tab 2: Integrals ----
    with tabs[1]:
        render_integrals_tab()
    
    # ---- Tab 3: Limits ----
    with tabs[2]:
        render_limits_tab()
    
    # ---- Tab 4: Series Expansion ----
    with tabs[3]:
        render_series_tab()
    
    # ---- Tab 5: Differential Equations ----
    with tabs[4]:
        render_differential_equations_tab()

def render_derivatives_tab():
    """Render the derivatives tab"""
    st.subheader("Derivatives")
    
    # Expression input
    expr_input = st.text_input(
        "Enter a function f(x):",
        value=st.session_state.get("expr_derivative", "x^3 - 2*x^2 + 3*x - 5"),
        key="expr_derivative_input"
    )
    
    # Parse the expression
    x = symbols('x')
    expr, success, error_msg = parse_expression(expr_input, [x])
    
    if not success:
        st.error(error_msg)
        return
    
    # Save to session state and history
    st.session_state.expr_derivative = expr_input
    add_to_history(expr_input)
    
    # Derivative settings
    st.markdown("#### Derivative Settings")
    
    order = st.number_input(
        "Order of derivative:",
        min_value=1,
        max_value=5,
        value=1,
        key="derivative_order"
    )

    plot_deriv = st.checkbox("Plot derivative", True, key="plot_derivative")
    
    if plot_deriv:
        # Plot settings in an expander (collapsed by default)
        with st.expander("Plot Settings", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                x_min = st.number_input("x min", value=-5.0, key="x_min_deriv")

            with col2:
                x_max = st.number_input("x max", value=5.0, key="x_max_deriv")
            
            plot_original = st.checkbox("Show original function", True, key="show_original_function_deriv")
    
    # Calculate the derivative
    if st.button("Calculate Derivative", key="calculate_derivative"):
        derivative = calculate_derivative(expr, x, order)
        
        if derivative is not None:
            # Display the derivative
            st.markdown("#### Derivative")
            
            if order == 1:
                st.latex(f"f'(x) = {sp.latex(derivative)}")
            else:
                st.latex(f"f^{{{order}}}(x) = {sp.latex(derivative)}")
            
            # Add derivative to history
            add_to_history(str(derivative))
            
            # Plot the derivative if requested
            if plot_deriv:
                if x_min >= x_max:
                    st.error("x_min must be less than x_max")
                else:
                    x_vals, y_vals_original, y_vals_derivative, derivative_expr = plot_derivative(
                        expr, x, (x_min, x_max), order
                    )
                    
                    if x_vals is not None:
                        # Create figure for plotting
                        fig, ax = plt.subplots(figsize=(10, 6))
                        
                        # Plot original function if requested
                        if plot_original:
                            ax.plot(x_vals, y_vals_original, 'b-', label=f'$f(x) = {sp.latex(expr)}$')
                        
                        # Plot derivative
                        if order == 1:
                            label = f"$f'(x) = {sp.latex(derivative_expr)}$"
                        else:
                            label = f"$f^{{{order}}}(x) = {sp.latex(derivative_expr)}$"
                        
                        ax.plot(x_vals, y_vals_derivative, 'r-', label=label)
                        
                        # Set labels and title
                        ax.set_xlabel('$x$')
                        ax.set_ylabel('$y$')
                        if order == 1:
                            ax.set_title('Function and its Derivative', fontsize=14)
                        else: 
                            ax.set_title(f'Function and its {order}{"nd" if order == 2 else "rd" if order == 3 else "th"} Derivative', fontsize=14)
                        
                        # Add grid and legend
                        ax.grid(True, linestyle='--', alpha=0.7)
                        ax.legend(fontsize=10)
                        
                        # Display the plot
                        st.pyplot(fig)

def render_integrals_tab():
    """Render the integrals tab"""
    st.subheader("Integrals")
    
    # Expression input
    expr_input = st.text_input(
        "Enter a function f(x):",
        value=st.session_state.get("expr_integral", "x^2 - 3*x + 2"),
        key="expr_integral_input"
    )
    
    # Parse the expression
    x = symbols('x')
    expr, success, error_msg = parse_expression(expr_input, [x])
    
    if not success:
        st.error(error_msg)
        return
    
    # Save to session state and history
    st.session_state.expr_integral = expr_input
    add_to_history(expr_input)
    
    # Integral settings
    st.markdown("#### Integral Settings")
    
    # Choose between definite and indefinite integral
    integral_type = st.radio(
        "Integral type:",
        ["Indefinite", "Definite"],
        key="integral_type"
    )
    
    # For definite integral, get limits
    lower_bound = None
    upper_bound = None
    
    if integral_type == "Definite":
        col1, col2 = st.columns(2)
        
        with col1:
            lower_bound = st.number_input("Lower bound a:", value=0.0, key="lower_bound")
        
        with col2:
            upper_bound = st.number_input("Upper bound b:", value=1.0, key="upper_bound")
        
        if lower_bound >= upper_bound:
            st.warning("Lower bound should be less than upper bound")
    
    # Plot settings
    show_integral = st.checkbox("Plot integral", True, key="plot_integral")
    
    if show_integral:
        with st.expander("Plot Settings", expanded=False):
            col1, col2 = st.columns(2)
            
            with col1:
                x_min = st.number_input("x min", value=-5.0, key="x_min_integ")

            with col2:
                x_max = st.number_input("x max", value=5.0, key="x_max_integ")
            
            plot_original = st.checkbox("Show original function", True, key="show_original_function_integ")
            plot_antideriv = st.checkbox("Show antiderivative", True, key="show_antiderivative")
    
    # Calculate the integral
    if st.button("Calculate Integral", key="calculate_integral"):
        # For definite integral, we need bounds
        if integral_type == "Definite":
            limits = (lower_bound, upper_bound)
        else:
            limits = None
        
        # Calculate the integral
        integral = calculate_integral(expr, x, limits)
        
        if integral is not None:
            # Display the integral
            st.markdown("#### Integral")
            
            if integral_type == "Indefinite":
                st.latex(f"\\int {sp.latex(expr)} \\, dx = {sp.latex(integral)} + C")
            else:
                st.latex(f"\\int_{{{lower_bound}}}^{{{upper_bound}}} {sp.latex(expr)} \\, dx = {sp.latex(integral)}")
                
                # Try to evaluate the result numerically
                try:
                    approx = float(integral)
                    st.markdown(f"Approximate value: **{approx:.8g}**")
                except:
                    pass
            
            # Add integral to history
            add_to_history(str(integral))
            
            # Plot the integral if requested
            if show_integral:
                if x_min >= x_max:
                    st.error("x_min must be less than x_max")
                else:
                    # Prepare the plot data
                    if integral_type == "Definite":
                        plot_limits = (lower_bound, upper_bound)
                    else:
                        plot_limits = None
                    
                    x_vals, y_vals_original, y_vals_integral, shaded_region, indefinite_integral = plot_integral(
                        expr, x, (x_min, x_max), plot_limits
                    )
                    
                    if x_vals is not None:
                        # Create figure for plotting
                        fig, ax = plt.subplots(figsize=(10, 6))
                        
                        # Plot original function if requested
                        if plot_original:
                            ax.plot(x_vals, y_vals_original, 'b-', label=f'$f(x) = {sp.latex(expr)}$')
                        
                        # Plot antiderivative if requested
                        if plot_antideriv:
                            ax.plot(x_vals, y_vals_integral, 'g-', label=f'$F(x) = {sp.latex(indefinite_integral)} + C$')
                        
                        # For definite integral, shade the area
                        if integral_type == "Definite" and shaded_region is not None:
                            shade_x, shade_y = shaded_region
                            ax.fill_between(shade_x, 0, shade_y, alpha=0.3, color='red')
                            
                            # Add bounds to plot
                            ax.axvline(x=lower_bound, color='r', linestyle='--', alpha=0.5)
                            ax.axvline(x=upper_bound, color='r', linestyle='--', alpha=0.5)
                        
                        # Set labels and title
                        ax.set_xlabel('$x$')
                        ax.set_ylabel('$y$')
                        if integral_type == "Indefinite":
                            ax.set_title('Function and its Antiderivative', fontsize=14)
                        else:
                            ax.set_title(f'Definite Integral from ${lower_bound}$ to ${upper_bound}$', fontsize=14)
                        
                        # Add grid and legend
                        ax.grid(True, linestyle='--', alpha=0.7)
                        ax.legend(fontsize=10)
                        
                        # Display the plot
                        st.pyplot(fig)

def render_limits_tab():
    """Render the limits tab"""
    st.subheader("Limits")
    
    # Expression input
    expr_input = st.text_input(
        "Enter a function f(x):",
        value=st.session_state.get("expr_limit", "sin(x)/x"),
        key="expr_limit_input"
    )
    
    # Parse the expression
    x = symbols('x')
    expr, success, error_msg = parse_expression(expr_input, [x])
    
    if not success:
        st.error(error_msg)
        return
    
    # Save to session state and history
    st.session_state.expr_limit = expr_input
    add_to_history(expr_input)
    
    # Limit settings
    st.markdown("#### Limit Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        approach_to = st.number_input(
            "x approaches:",
            value=0.0,
            key="approach_to"
        )
    
    with col2:
        direction = st.selectbox(
            "From direction:",
            [None, "+", "-"],
            format_func=lambda x: {
                None: "Both sides",
                "+": "Right (x → a+)",
                "-": "Left (x → a-)"
            }.get(x, x),
            key="direction"
        )
    
    # Calculate the limit
    if st.button("Calculate Limit", key="calculate_limit"):
        limit_result = calculate_limit(expr, x, approach_to, direction)
        
        if limit_result is not None:
            # Display the limit
            st.markdown("#### Limit Result")
            
            direction_str = ""
            if direction == "+":
                direction_str = "^+"
            elif direction == "-":
                direction_str = "^-"
            
            st.latex(f"\\lim_{{{x} \\to {approach_to}{direction_str}}} {sp.latex(expr)} = {sp.latex(limit_result)}")
            
            # Try to evaluate the result numerically
            try:
                approx = float(limit_result)
                st.markdown(f"Approximate value: **{approx:.8g}**")
            except:
                pass
            
            # Add limit to history
            add_to_history(f"Limit of {expr_input} as x approaches {approach_to}")

def render_series_tab():
    """Render the series expansion tab"""
    st.subheader("Series Expansion")
    
    # Expression input
    expr_input = st.text_input(
        "Enter a function f(x):",
        value=st.session_state.get("expr_series", "exp(x)"),
        key="expr_series_input"
    )
    
    # Parse the expression
    x = symbols('x')
    expr, success, error_msg = parse_expression(expr_input, [x])
    
    if not success:
        st.error(error_msg)
        return
    
    # Save to session state and history
    st.session_state.expr_series = expr_input
    
    # Series settings
    st.markdown("#### Series Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        around_point = st.number_input(
            "Expand around x =",
            value=0.0,
            key="around_point"
        )
    
    with col2:
        order = st.number_input(
            "Order of expansion:",
            min_value=1,
            max_value=10,
            value=5,
            key="series_order"
        )
    
    # Calculate the series expansion
    if st.button("Calculate Series", key="calculate_series"):
        series_result = calculate_series_expansion(expr, x, around_point, order)
        
        if series_result is not None:
            # Display the series expansion
            st.markdown("#### Series Expansion")
            
            st.latex(f"{sp.latex(expr)} = {sp.latex(series_result)}")
            
            # Add input expression to history
            add_to_history(expr_input)
            
            # Add series to history
            add_to_history(f"Series expansion of {expr_input} around {around_point}")
            
            # Display the expansion terms separately
            st.markdown("##### Terms of the Expansion")
            
            # Extract individual terms
            terms = series_result.removeO().as_ordered_terms()
            
            for i, term in enumerate(terms):
                st.latex(f"\\text{{Term {i+1}}}: {sp.latex(term)}")

def render_differential_equations_tab():
    """Render the differential equations tab"""
    st.subheader("Differential Equations")
    
    # Choose the order of the ODE
    ode_order = st.selectbox(
        "Order of differential equation:",
        [1, 2],
        format_func=lambda x: f"{x}{'st' if x == 1 else 'nd'} Order ODE",
        key="ode_order"
    )
    
    # Setup variable and function
    x = symbols('x')
    y = Function('y')(x)
    y_prime = y.diff(x)
    
    if ode_order == 2:
        y_double_prime = y.diff(x, 2)
    
    # ODE input
    st.markdown("#### Enter Differential Equation")
    st.markdown("Enter the equation in the form: dy/dx = f(x, y) or d²y/dx² = f(x, y, dy/dx)")
    
    # For first order ODE
    if ode_order == 1:
        ode_input = st.text_input(
            "Right-hand side f(x, y):",
            value=st.session_state.get("ode_first_order", "x + y"),
            key="ode_input"
        )
        
        try:
            rhs = parse_expr(ode_input.replace("y'", "y_prime").replace("y", "y"))
            equation = Eq(y_prime, rhs)
        except Exception as e:
            st.error(f"Error parsing equation: {str(e)}")
            return
    # For second order ODE
    else:
        ode_input = st.text_input(
            "Right-hand side f(x, y, dy/dx):",
            value=st.session_state.get("ode_second_order", "-y"),
            key="ode_input"
        )
        
        try:
            rhs = parse_expr(ode_input.replace("y''", "y_double_prime").replace("y'", "y_prime").replace("y", "y"))
            equation = Eq(y_double_prime, rhs)
        except Exception as e:
            st.error(f"Error parsing equation: {str(e)}")
            return
    
    # Save to session state
    if ode_order == 1:
        st.session_state.ode_first_order = ode_input
    else:
        st.session_state.ode_second_order = ode_input
    
    # Add to history
    add_to_history(f"ODE: {ode_input}")
    
    # Display the parsed equation
    st.markdown("#### Differential Equation")
    
    if ode_order == 1:
        st.latex(f"\\frac{{dy}}{{dx}} = {sp.latex(rhs)}")
    else:
        st.latex(f"\\frac{{d^2y}}{{dx^2}} = {sp.latex(rhs)}")
    
    # Initial conditions
    st.markdown("##### Initial Conditions (Optional)")
    
    use_ic = st.checkbox("Use initial conditions", False, key="use_initial_conditions")
    
    if use_ic:
        if ode_order == 1:
            col1, col2 = st.columns(2)
            
            with col1:
                x0 = st.number_input("x₀:", value=0.0, key="x0")
            
            with col2:
                y0 = st.number_input("y(x₀):", value=1.0, key="y0")
            
            ics = {y.subs(x, x0): y0}
        else:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                x0 = st.number_input("x₀:", value=0.0, key="x0")
            
            with col2:
                y0 = st.number_input("y(x₀):", value=1.0, key="y0")
            
            with col3:
                y_prime0 = st.number_input("y'(x₀):", value=0.0, key="y_prime0")
            
            ics = {y.subs(x, x0): y0, y_prime.subs(x, x0): y_prime0}
    else:
        ics = None
    
    # Solve the ODE
    if st.button("Solve Differential Equation", key="solve_ode"):
        solution = solve_differential_equation(equation, Function('y'), x, ics)
        
        if solution is not None:
            # Display the solution
            st.markdown("##### Solution")
            
            st.latex(f"{sp.latex(solution)}")
            
            # Plot the solution
            st.markdown("##### Solution Plot")
            
            try:
                # Extract the solution function
                sol_func = solution.rhs
                
                # Try to simplify the solution if possible
                try:
                    sol_func = sp.simplify(sol_func)
                except:
                    pass
                
                try:
                    # Generate x values
                    x_vals = np.linspace(-5, 5, 1000)
                    
                    # Check if the solution contains arbitrary constants
                    arbitrary_constants = [sym for sym in sol_func.free_symbols if sym != x]
                    
                    if arbitrary_constants:
                        st.info(f"Solution contains arbitrary constants: {', '.join([str(c) for c in arbitrary_constants])}")
                        # Substitute arbitrary constants with numerical values for plotting
                        subs_dict = {c: 1.0 for c in arbitrary_constants}
                        sol_func_subs = sol_func.subs(subs_dict)
                        st.info(f"For plotting purposes, all constants are set to 1.0")
                    else:
                        sol_func_subs = sol_func
                    
                    # Create a callable function from the solution
                    try:
                        f_sol = sp.lambdify(x, sol_func_subs, "numpy")
                        y_vals = f_sol(x_vals)
                    except Exception as e:
                        # Alternative approach using sympy's evalf
                        st.info("Using alternative method for plotting")
                        y_vals = np.array([float(sol_func_subs.subs(x, val).evalf()) for val in x_vals])
                    
                    # Create figure for plotting
                    fig, ax = plt.subplots(figsize=(10, 6))
                    
                    # Plot solution
                    ax.plot(x_vals, y_vals, 'b-', label=f'$\\mathrm{{Solution}}: {sp.latex(sol_func)}$')
                    
                    # If initial conditions were used, mark the point
                    if use_ic:
                        ax.plot([x0], [y0], 'ro', label=f'$\\mathrm{{Initial\\ point}}: ({x0}, {y0})$')
                    
                    # Set labels and title
                    ax.set_xlabel('$x$')
                    ax.set_ylabel('$y$')
                    ax.set_title('Solution to the Differential Equation', fontsize=14)
                    
                    # Add grid and legend
                    ax.grid(True, linestyle='--', alpha=0.7)
                    ax.legend(fontsize=10)
                    
                    # Display the plot
                    st.pyplot(fig)
                except Exception as e:
                    st.warning(f"Could not generate plot data: {str(e)}")
                    # Display the solution as LaTeX only
                    st.info("Solution displayed as equation only (plotting not available)")
            except Exception as e:
                st.warning(f"Could not plot the solution: {str(e)}")
        else:
            st.warning("Could not find a solution for this differential equation") 