import streamlit as st
import numpy as np
import sympy as sp
from sympy import symbols, parse_expr, Matrix, Eq

from utils.common import parse_expression, add_to_history
from utils.computation import (
    symbolic_calculation, numeric_calculation, 
    solve_equation, solve_system, matrix_operations
)

def render_calculator_page():
    """Render the calculator page"""
    st.header("Mathematics Calculator")
    
    # Create tabs for different calculator functions
    tabs = st.tabs([
        "Symbolic Calculator", 
        "Numeric Calculator", 
        "Equation Solver", 
        "Matrix Calculator"
    ])
    
    # ---- Tab 1: Symbolic Calculator ----
    with tabs[0]:
        render_symbolic_calculator_tab()
    
    # ---- Tab 2: Numeric Calculator ----
    with tabs[1]:
        render_numeric_calculator_tab()
    
    # ---- Tab 3: Equation Solver ----
    with tabs[2]:
        render_equation_solver_tab()
    
    # ---- Tab 4: Matrix Calculator ----
    with tabs[3]:
        render_matrix_calculator_tab()

def render_symbolic_calculator_tab():
    """Render the symbolic calculator tab"""
    st.subheader("Symbolic Calculator")
    
    # Expression input
    expr_input = st.text_input(
        "Enter a mathematical expression:",
        value=st.session_state.get("expr_symbolic", "x^2 + 2*x + 1"),
        key="expr_symbolic_input"
    )
    
    # Parse the expression
    expr, success, error_msg = parse_expression(expr_input)
    
    if not success:
        st.error(error_msg)
        return
    
    # Save to session state and history
    st.session_state.expr_symbolic = expr_input
    
    # Display the parsed expression
    st.markdown("#### Parsed Expression")
    st.latex(sp.latex(expr))
    
    # Select operation to perform
    st.markdown("#### Select Operation")
    operation = st.selectbox(
        "Choose a symbolic operation:",
        ["expand", "factor", "simplify"],
        key="symbolic_operation",
        format_func=lambda x: {
            "expand": "Expand Expression",
            "factor": "Factor Expression",
            "simplify": "Simplify Expression"
        }.get(x, x)
    )
    
    # Perform and display the calculation
    if st.button("Calculate", key="symbolic_calculate"):
        result = symbolic_calculation(expr, operation)
        
        st.markdown("##### Result")
        st.latex(sp.latex(result))
        
        # Show the operation performed
        st.markdown(f"Operation performed: **{operation}**")
        
        # Add result to history
        add_to_history(str(result))

def render_numeric_calculator_tab():
    """Render the numeric calculator tab"""
    st.subheader("Numeric Calculator")
    
    st.markdown("""
    <style>
    .stHorizontalBlock {
        align-items: end;
    }
    </style>
    """, unsafe_allow_html=True)

    # Expression input
    expr_input = st.text_input(
        "Enter a mathematical expression:",
        value=st.session_state.get("expr_numeric", "sin(x) + y^2"),
        key="expr_numeric_input"
    )
    
    # Variable declaration
    st.markdown("#### Define Variables")
    
    # Let user add variables
    if "numeric_vars" not in st.session_state:
        st.session_state.numeric_vars = ["x", "y"]
    
    if "numeric_values" not in st.session_state:
        st.session_state.numeric_values = [0.0, 0.0]
    
    # Show existing variables
    var_cols = st.columns(min(3, len(st.session_state.numeric_vars)))
    
    updated_values = []
    for i, var_name in enumerate(st.session_state.numeric_vars):
        with var_cols[i % 3]:
            val = st.number_input(
                f"{var_name} =",
                value=st.session_state.numeric_values[i],
                key=f"var_{var_name}"
            )
            updated_values.append(val)
    
    st.session_state.numeric_values = updated_values
    
    # Add new variable
    new_var_cols = st.columns([3, 1])
    with new_var_cols[0]:
        new_var = st.text_input("Add new variable (optional):", key="new_var_name")
    
    with new_var_cols[1]:
        if st.button("Add Variable") and new_var:
            if new_var not in st.session_state.numeric_vars:
                st.session_state.numeric_vars.append(new_var)
                st.session_state.numeric_values.append(0.0)
                st.rerun()
            else:
                st.warning(f"Variable '{new_var}' already exists")
    
    # Create variable symbols
    var_symbols = [symbols(var) for var in st.session_state.numeric_vars]
    
    # Parse the expression
    expr, success, error_msg = parse_expression(expr_input, var_symbols)
    
    if not success:
        st.error(error_msg)
        return
    
    # Save to session state and history
    st.session_state.expr_numeric = expr_input
    
    # Perform and display the calculation
    if st.button("Calculate", key="numeric_calculate"):
        # Perform numeric substitution
        result = numeric_calculation(expr, var_symbols, st.session_state.numeric_values)
        
        if result is not None:
            st.markdown("##### Result")
            st.latex(f"{sp.latex(expr)} = {result}")
            
            # Display the substitution performed
            substitution_str = ", ".join([f"{var} = {val}" for var, val in 
                                        zip(st.session_state.numeric_vars, st.session_state.numeric_values)])
            st.markdown(f"Substitution: **{substitution_str}**")

def render_equation_solver_tab():
    """Render the equation solver tab"""
    st.subheader("Equation Solver")
    
    # Create tabs for single equation and system of equations
    eq_tabs = st.tabs(["Single Equation", "System of Equations"])
    
    # ---- Single Equation Solver ----
    with eq_tabs[0]:
        st.markdown("#### Solve for x in: f(x) = g(x)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            lhs_input = st.text_input(
                "Left side f(x):",
                value=st.session_state.get("equation_lhs", "x^2 + 2*x"),
                key="equation_lhs_input"
            )
        
        with col2:
            rhs_input = st.text_input(
                "Right side g(x):",
                value=st.session_state.get("equation_rhs", "5"),
                key="equation_rhs_input"
            )
        
        # Create variable symbol
        x = symbols('x')
        
        # Parse expressions
        lhs, lhs_success, lhs_error = parse_expression(lhs_input, [x])
        rhs, rhs_success, rhs_error = parse_expression(rhs_input, [x])
        
        if not lhs_success:
            st.error(f"Error in left side: {lhs_error}")
            return
        
        if not rhs_success:
            st.error(f"Error in right side: {rhs_error}")
            return
        
        # Save to session state
        st.session_state.equation_lhs = lhs_input
        st.session_state.equation_rhs = rhs_input
        
        # Display the equation
        st.markdown("##### Equation to Solve")
        st.latex(f"{sp.latex(lhs)} = {sp.latex(rhs)}")
        
        # Solve the equation
        if st.button("Solve Equation", key="solve_single"):
            solutions = solve_equation(lhs, rhs, x)
            
            if solutions:
                st.markdown("###### Solutions")
                
                if len(solutions) == 1:
                    st.latex(f"x = {sp.latex(solutions[0])}")
                    
                    # Try to evaluate the solution numerically
                    try:
                        approx = float(solutions[0])
                        st.markdown(f"Approximate value: **{approx:.8g}**")
                    except:
                        pass
                else:
                    for i, sol in enumerate(solutions):
                        st.latex(f"x_{i+1} = {sp.latex(sol)}")
                        
                        # Try to evaluate the solution numerically
                        try:
                            approx = float(sol)
                            st.markdown(f"x_{i+1} ≈ **{approx:.8g}**")
                        except:
                            pass
            else:
                st.warning("No solutions found")
    
    # ---- System of Equations Solver ----
    with eq_tabs[1]:
        st.markdown("#### Solve System of Equations")
        
        # Let user add equations
        if "system_equations" not in st.session_state:
            st.session_state.system_equations = ["x + y = 5", "2*x - y = 1"]
        
        if "system_variables" not in st.session_state:
            st.session_state.system_variables = ["x", "y"]
        
        # Variable declaration
        st.markdown("#### Define Variables")
        variables_input = st.text_input(
            "Enter variable names separated by commas:",
            value=",".join(st.session_state.system_variables),
            key="system_variables_input"
        )
        
        # Update variables list
        var_names = [v.strip() for v in variables_input.split(",") if v.strip()]
        if var_names:
            st.session_state.system_variables = var_names
        else:
            st.error("Please enter at least one variable name")
            return
        
        # Create variable symbols
        var_symbols = [symbols(var) for var in st.session_state.system_variables]
        
        # Equation input
        st.markdown("#### Enter Equations")
        
        updated_equations = []
        for i, eq in enumerate(st.session_state.system_equations):
            eq_input = st.text_input(
                f"Equation {i+1}:",
                value=eq,
                key=f"equation_{i}"
            )
            updated_equations.append(eq_input)
        
        st.session_state.system_equations = updated_equations
        
        # Add/remove equation buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Add Equation"):
                st.session_state.system_equations.append("0")
                st.rerun()
        
        with col2:
            if st.button("Remove Equation") and len(st.session_state.system_equations) > 1:
                st.session_state.system_equations.pop()
                st.rerun()
        
        # Parse equations
        parsed_equations = []
        for i, eq_str in enumerate(st.session_state.system_equations):
            try:
                if "=" in eq_str:
                    lhs_str, rhs_str = eq_str.split("=", 1)
                    lhs = parse_expr(lhs_str.strip())
                    rhs = parse_expr(rhs_str.strip())
                    eq = Eq(lhs, rhs)
                else:
                    # If no equals sign, assume equation is expression = 0
                    expr = parse_expr(eq_str.strip())
                    eq = Eq(expr, 0)
                
                parsed_equations.append(eq)
            except Exception as e:
                st.error(f"Error parsing equation {i+1}: {str(e)}")
                return
        
        # Display the system
        st.markdown("##### System to Solve")
        for eq in parsed_equations:
            st.latex(sp.latex(eq))
        
        # Solve the system
        if st.button("Solve System", key="solve_system"):
            solution = solve_system(parsed_equations, var_symbols)
            
            if solution:
                st.markdown("###### Solution")
                
                # Handle dictionary or list result
                if isinstance(solution, dict):
                    for var, val in solution.items():
                        st.latex(f"{sp.latex(var)} = {sp.latex(val)}")
                        
                        # Try to evaluate the solution numerically
                        try:
                            approx = float(val)
                            st.markdown(f"{var} ≈ **{approx:.8g}**")
                        except:
                            pass
                elif isinstance(solution, list):
                    for i, sol_dict in enumerate(solution):
                        st.markdown(f"**Solution {i+1}:**")
                        for var, val in sol_dict.items():
                            st.latex(f"{sp.latex(var)} = {sp.latex(val)}")
            else:
                st.warning("No solutions found")

def render_matrix_calculator_tab():
    """Render the matrix calculator tab"""
    st.subheader("Matrix Calculator")
    
    # Matrix A input
    st.markdown("#### Matrix A")
    
    # Set default dimensions
    if "matrix_a_rows" not in st.session_state:
        st.session_state.matrix_a_rows = 2
    
    if "matrix_a_cols" not in st.session_state:
        st.session_state.matrix_a_cols = 2
    
    # Dimension controls for Matrix A
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        rows_a = st.number_input(
            "Rows:",
            min_value=1,
            max_value=10,
            value=st.session_state.matrix_a_rows,
            key="matrix_a_rows_input"
        )
    
    with col2:
        cols_a = st.number_input(
            "Columns:",
            min_value=1,
            max_value=10,
            value=st.session_state.matrix_a_cols,
            key="matrix_a_cols_input"
        )
    
    # Update dimensions if changed
    if rows_a != st.session_state.matrix_a_rows or cols_a != st.session_state.matrix_a_cols:
        st.session_state.matrix_a_rows = rows_a
        st.session_state.matrix_a_cols = cols_a
    
    # Initialize matrix A if not already in session state
    if "matrix_a" not in st.session_state or st.session_state.matrix_a.shape != (rows_a, cols_a):
        st.session_state.matrix_a = np.zeros((rows_a, cols_a))
    
    # Input fields for Matrix A
    matrix_a_values = np.zeros((rows_a, cols_a))
    for i in range(rows_a):
        cols = st.columns(cols_a)
        for j in range(cols_a):
            with cols[j]:
                matrix_a_values[i, j] = st.number_input(
                    f"A[{i+1},{j+1}]",
                    value=float(st.session_state.matrix_a[i, j]),
                    key=f"A_{i}_{j}"
                )
    
    # Update matrix A in session state
    st.session_state.matrix_a = matrix_a_values
    
    # Create SymPy Matrix A
    matrix_a = Matrix(matrix_a_values.tolist())
    
    # Display Matrix A
    st.markdown("#### Matrix A")
    st.latex(f"A = {sp.latex(matrix_a)}")
    
    # Operation selection
    st.markdown("#### Select Operation")
    operation = st.selectbox(
        "Choose matrix operation:",
        ["det", "inv", "transpose", "multiply", "add"],
        key="matrix_operation",
        format_func=lambda x: {
            "det": "Determinant",
            "inv": "Inverse",
            "transpose": "Transpose",
            "multiply": "Multiply by Matrix B",
            "add": "Add Matrix B"
        }.get(x, x)
    )
    
    # For binary operations, get Matrix B
    if operation in ["multiply", "add"]:
        st.markdown("##### Matrix B")
        
        # Set default dimensions for Matrix B
        if "matrix_b_rows" not in st.session_state:
            st.session_state.matrix_b_rows = rows_a if operation == "add" else cols_a
        
        if "matrix_b_cols" not in st.session_state:
            st.session_state.matrix_b_cols = cols_a if operation == "add" else 1
        
        # Adjust Matrix B dimensions based on operation
        if operation == "add" and (st.session_state.matrix_b_rows != rows_a or st.session_state.matrix_b_cols != cols_a):
            st.session_state.matrix_b_rows = rows_a
            st.session_state.matrix_b_cols = cols_a
        elif operation == "multiply" and st.session_state.matrix_b_rows != cols_a:
            st.session_state.matrix_b_rows = cols_a
        
        # Dimension controls for Matrix B
        col1, col2 = st.columns(2)
        
        with col1:
            rows_b = st.number_input(
                "Rows:",
                min_value=1,
                max_value=10,
                value=st.session_state.matrix_b_rows,
                key="matrix_b_rows_input",
                disabled=(operation == "add")
            )
        
        with col2:
            cols_b = st.number_input(
                "Columns:",
                min_value=1,
                max_value=10,
                value=st.session_state.matrix_b_cols,
                key="matrix_b_cols_input"
            )
        
        # Update dimensions if changed
        if rows_b != st.session_state.matrix_b_rows or cols_b != st.session_state.matrix_b_cols:
            st.session_state.matrix_b_rows = rows_b
            st.session_state.matrix_b_cols = cols_b
        
        # Initialize matrix B if not already in session state
        if "matrix_b" not in st.session_state or st.session_state.matrix_b.shape != (rows_b, cols_b):
            st.session_state.matrix_b = np.zeros((rows_b, cols_b))
        
        # Input fields for Matrix B
        matrix_b_values = np.zeros((rows_b, cols_b))
        for i in range(rows_b):
            cols = st.columns(cols_b)
            for j in range(cols_b):
                with cols[j]:
                    matrix_b_values[i, j] = st.number_input(
                        f"B[{i+1},{j+1}]",
                        value=float(st.session_state.matrix_b[i, j]),
                        key=f"B_{i}_{j}"
                    )
        
        # Update matrix B in session state
        st.session_state.matrix_b = matrix_b_values
        
        # Create SymPy Matrix B
        matrix_b = Matrix(matrix_b_values.tolist())
        
        # Display Matrix B
        st.markdown("##### Matrix B")
        st.latex(f"B = {sp.latex(matrix_b)}")
    else:
        matrix_b = None
    
    # Perform matrix operation
    if st.button("Calculate", key="matrix_calculate"):
        # Check if operation is valid
        operation_valid = True
        
        if operation == "det" and matrix_a.shape[0] != matrix_a.shape[1]:
            st.error("Determinant requires a square matrix")
            operation_valid = False
        
        if operation == "inv" and matrix_a.shape[0] != matrix_a.shape[1]:
            st.error("Inverse requires a square matrix")
            operation_valid = False
        
        if operation == "multiply" and matrix_a.shape[1] != matrix_b.shape[0]:
            st.error(f"Cannot multiply matrices of dimensions {matrix_a.shape} and {matrix_b.shape}")
            operation_valid = False
        
        if operation == "add" and matrix_a.shape != matrix_b.shape:
            st.error(f"Cannot add matrices of dimensions {matrix_a.shape} and {matrix_b.shape}")
            operation_valid = False
        
        if operation_valid:
            result = matrix_operations(matrix_a, operation, matrix_b)
            
            if result is not None:
                st.markdown("###### Result")
                
                if operation == "det":
                    st.latex(f"|A| = {sp.latex(result)}")
                    
                    # Try to evaluate the result numerically
                    try:
                        approx = float(result)
                        st.markdown(f"Approximate value: **{approx:.8g}**")
                    except:
                        pass
                else:
                    st.latex(sp.latex(result)) 