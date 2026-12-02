import numpy as np
import sympy as sp
from sympy import (
    symbols, diff, integrate, limit, summation, 
    series, solve, dsolve, Eq, Function
)
import streamlit as st
from utils.common import expr_to_callable

def calculate_derivative(expr, var_symbol, order=1):
    """
    Calculate the derivative of an expression.
    
    Args:
        expr: SymPy expression
        var_symbol: SymPy symbol for the variable
        order (int): Order of the derivative
    
    Returns:
        SymPy expression: The derivative
    """
    try:
        return diff(expr, var_symbol, order)
    except Exception as e:
        st.error(f"Error calculating derivative: {str(e)}")
        return None

def plot_derivative(expr, var_symbol, x_range, order=1):
    """
    Calculate derivative and prepare data for plotting.
    
    Args:
        expr: SymPy expression
        var_symbol: SymPy symbol for the variable
        x_range: Tuple of (min_x, max_x)
        order (int): Order of the derivative
    
    Returns:
        tuple: (x_values, y_values_original, y_values_derivative)
    """
    try:
        # Calculate derivative
        derivative = diff(expr, var_symbol, order)
        
        # Create callable functions
        f_original = expr_to_callable(expr, [var_symbol])
        f_derivative = expr_to_callable(derivative, [var_symbol])
        
        # Generate x values
        x_min, x_max = x_range
        x_vals = np.linspace(x_min, x_max, 1000)
        
        # Compute y values for original function and derivative
        y_vals_original = f_original(x_vals)
        y_vals_derivative = f_derivative(x_vals)
        
        return x_vals, y_vals_original, y_vals_derivative, derivative
    except Exception as e:
        st.error(f"Error preparing derivative plot: {str(e)}")
        return None, None, None, None

def calculate_integral(expr, var_symbol, limits=None):
    """
    Calculate the integral of an expression.
    
    Args:
        expr: SymPy expression
        var_symbol: SymPy symbol for the variable
        limits: Optional tuple (lower_bound, upper_bound) for definite integral
    
    Returns:
        SymPy expression: The integral
    """
    try:
        if limits is None:
            # Indefinite integral
            return integrate(expr, var_symbol)
        else:
            # Definite integral
            lower, upper = limits
            return integrate(expr, (var_symbol, lower, upper))
    except Exception as e:
        st.error(f"Error calculating integral: {str(e)}")
        return None

def plot_integral(expr, var_symbol, x_range, limits=None):
    """
    Calculate integral and prepare data for plotting.
    
    Args:
        expr: SymPy expression
        var_symbol: SymPy symbol for the variable
        x_range: Tuple of (min_x, max_x)
        limits: Optional tuple (lower_bound, upper_bound) for definite integral
    
    Returns:
        tuple: (x_values, y_values_original, y_values_integral, shaded_region)
    """
    try:
        # Calculate indefinite integral
        indefinite_integral = integrate(expr, var_symbol)
        
        # Create callable functions
        f_original = expr_to_callable(expr, [var_symbol])
        f_integral = expr_to_callable(indefinite_integral, [var_symbol])
        
        # Generate x values
        x_min, x_max = x_range
        x_vals = np.linspace(x_min, x_max, 1000)
        
        # Compute y values for original function and integral
        y_vals_original = f_original(x_vals)
        y_vals_integral = f_integral(x_vals)
        
        # Prepare data for shaded region if limits are provided
        shaded_region = None
        if limits is not None:
            lower, upper = limits
            # Only include x values within the limits
            mask = (x_vals >= lower) & (x_vals <= upper)
            shaded_x = x_vals[mask]
            shaded_y = y_vals_original[mask]
            shaded_region = (shaded_x, shaded_y)
        
        return x_vals, y_vals_original, y_vals_integral, shaded_region, indefinite_integral
    except Exception as e:
        st.error(f"Error preparing integral plot: {str(e)}")
        return None, None, None, None, None

def calculate_limit(expr, var_symbol, approach_to, direction=None):
    """
    Calculate the limit of an expression.
    
    Args:
        expr: SymPy expression
        var_symbol: SymPy symbol for the variable
        approach_to: Value that the variable approaches
        direction (str): Direction of approach ('+', '-', or None for both sides)
    
    Returns:
        SymPy expression: The limit value
    """
    try:
        if direction == '+':
            return limit(expr, var_symbol, approach_to, dir='+')
        elif direction == '-':
            return limit(expr, var_symbol, approach_to, dir='-')
        else:
            return limit(expr, var_symbol, approach_to)
    except Exception as e:
        st.error(f"Error calculating limit: {str(e)}")
        return None

def calculate_series_expansion(expr, var_symbol, around_point, order):
    """
    Calculate the series expansion of an expression.
    
    Args:
        expr: SymPy expression
        var_symbol: SymPy symbol for the variable
        around_point: Point around which to expand
        order (int): Order of the expansion
    
    Returns:
        SymPy expression: The series expansion
    """
    try:
        return series(expr, var_symbol, around_point, order)
    except Exception as e:
        st.error(f"Error calculating series expansion: {str(e)}")
        return None

def solve_differential_equation(equation, func, var_symbol, ics=None):
    """
    Solve an ordinary differential equation.
    
    Args:
        equation: SymPy equation representing the ODE
        func: SymPy Function object
        var_symbol: SymPy symbol for the independent variable
        ics: Optional dictionary of initial conditions
    
    Returns:
        SymPy expression: The solution
    """
    try:
        if ics:
            return dsolve(equation, func(var_symbol), ics=ics)
        else:
            return dsolve(equation, func(var_symbol))
    except Exception as e:
        st.error(f"Error solving differential equation: {str(e)}")
        return None 