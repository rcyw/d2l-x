import numpy as np
import sympy as sp
from sympy import (
    symbols, expand, factor, simplify, solve, 
    Matrix, det, transpose, Eq
)
from sympy.matrices import inverse
import streamlit as st

def symbolic_calculation(expr, operation, **kwargs):
    """
    Perform symbolic calculations on a mathematical expression.
    
    Args:
        expr: SymPy expression
        operation (str): Operation to perform (expand, factor, simplify)
        **kwargs: Additional parameters for the operation
    
    Returns:
        SymPy expression: Result of the calculation
    """
    try:
        if operation == "expand":
            return expand(expr)
        elif operation == "factor":
            return factor(expr)
        elif operation == "simplify":
            return simplify(expr)
        else:
            return expr
    except Exception as e:
        st.error(f"Error in symbolic calculation: {str(e)}")
        return expr

def numeric_calculation(expr, variables, values):
    """
    Perform numeric calculation by substituting values into an expression.
    
    Args:
        expr: SymPy expression
        variables: List of SymPy symbols
        values: List of numeric values to substitute
    
    Returns:
        float or complex: Numeric result
    """
    try:
        # Create substitution dictionary
        subs_dict = {var: val for var, val in zip(variables, values)}
        
        # Substitute values and evaluate
        result = expr.subs(subs_dict)
        
        # Try to convert to float if possible
        try:
            result = float(result)
        except:
            # If conversion to float fails, return the sympy result
            pass
        
        return result
    except Exception as e:
        st.error(f"Error in numeric calculation: {str(e)}")
        return None

def solve_equation(lhs, rhs, variable):
    """
    Solve an equation of the form lhs = rhs for the given variable.
    
    Args:
        lhs: SymPy expression (left-hand side)
        rhs: SymPy expression (right-hand side)
        variable: SymPy symbol to solve for
    
    Returns:
        list: Solutions to the equation
    """
    try:
        # Create equation object
        equation = Eq(lhs, rhs)
        
        # Solve the equation
        solutions = solve(equation, variable)
        
        return solutions
    except Exception as e:
        st.error(f"Error solving equation: {str(e)}")
        return []

def solve_system(equations, variables):
    """
    Solve a system of equations.
    
    Args:
        equations: List of SymPy equation objects
        variables: List of SymPy symbols to solve for
    
    Returns:
        dict: Solutions to the system
    """
    try:
        # Solve the system
        solution = solve(equations, variables)
        
        return solution
    except Exception as e:
        st.error(f"Error solving system of equations: {str(e)}")
        return {}

def matrix_operations(matrix_a, operation, matrix_b=None):
    """
    Perform matrix operations.
    
    Args:
        matrix_a: SymPy Matrix
        operation (str): Operation to perform (det, inv, transpose, multiply, add)
        matrix_b: SymPy Matrix, only used for binary operations
    
    Returns:
        SymPy Matrix or scalar: Result of the operation
    """
    try:
        if operation == "det":
            return det(matrix_a)
        elif operation == "inv":
            return matrix_a.inv()
        elif operation == "transpose":
            return transpose(matrix_a)
        elif operation == "multiply" and matrix_b is not None:
            return matrix_a * matrix_b
        elif operation == "add" and matrix_b is not None:
            return matrix_a + matrix_b
        else:
            st.error(f"Invalid matrix operation: {operation}")
            return matrix_a
    except Exception as e:
        st.error(f"Error in matrix operation: {str(e)}")
        return matrix_a 