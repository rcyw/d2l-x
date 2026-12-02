import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import streamlit as st
from utils.common import expr_to_callable

def plot_2d_function(expr, var_symbol, x_range, **kwargs):
    """
    Plot a 2D function using Matplotlib.
    
    Args:
        expr: SymPy expression
        var_symbol: SymPy symbol for the variable
        x_range: Tuple of (min_x, max_x)
        **kwargs: Additional plotting parameters
    
    Returns:
        matplotlib.figure.Figure: The figure object
    """
    # Get plot parameters from kwargs
    title = kwargs.get('title', 'Function Plot')
    xlabel = kwargs.get('xlabel', 'x')
    ylabel = kwargs.get('ylabel', 'f(x)')
    color = kwargs.get('color', 'blue')
    grid = kwargs.get('grid', True)
    num_points = kwargs.get('num_points', 1000)
    legend = kwargs.get('legend', True)
    debug = kwargs.get('debug', False)
    fig_width = kwargs.get('fig_width', 10)
    fig_height = kwargs.get('fig_height', 6)
    
    # Debug information
    if debug:
        st.write(f"Plotting expression: {expr}")
    
    # Create callable function from expression
    f = expr_to_callable(expr, [var_symbol])
    
    # Generate x values
    x_min, x_max = x_range
    x_vals = np.linspace(x_min, x_max, num_points)
    
    # Special case handling for exponential function
    # If the expression is e^x or similar, directly use numpy's exp function
    expr_str = str(expr)
    if debug:
        st.write(f"Expression string: {expr_str}")
    
    if expr_str == "exp(x)":
        if debug:
            st.write("Using direct numpy exponential function")
        y_vals = np.exp(x_vals)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        
        # Plot function
        ax.plot(x_vals, y_vals, color=color, label=f"$e^x$")
        
        # Set labels and title
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        
        # Add grid if requested
        if grid:
            ax.grid(True, linestyle='--', alpha=0.7)
        
        # Add legend if requested
        if legend:
            ax.legend()
        
        # Return figure object
        return fig
    
    # Compute y values
    try:
        # Try direct evaluation first (might work for some expressions)
        try:
            # Try with a single value first for testing
            test_val = float(x_min + 0.1 * (x_max - x_min))
            test_result = f(test_val)
            if debug:
                st.write(f"Test value evaluation: f({test_val}) = {test_result}")
            
            # If test value works, try vector evaluation
            y_vals = f(x_vals)
            if isinstance(y_vals, np.ndarray) and not np.issubdtype(y_vals.dtype, np.number):
                raise TypeError("Result is not numeric")
                
            # Handle infinity and NaN values
            if np.any(np.isinf(y_vals)) or np.any(np.isnan(y_vals)):
                if debug:
                    inf_count = np.sum(np.isinf(y_vals))
                    nan_count = np.sum(np.isnan(y_vals))
                    st.write(f"Warning: Found {inf_count} infinite values and {nan_count} NaN values")
                
                # Filter out infinity values for plotting
                y_vals = np.where(np.isinf(y_vals), np.nan, y_vals)
                
                # Additional check for extremely large values that might cause display issues
                # Especially useful for exponential functions
                median_y = np.nanmedian(np.abs(y_vals))
                threshold = 1e6 * median_y  # Arbitrary large multiplier
                if np.any(np.abs(y_vals) > threshold):
                    if debug:
                        large_vals = np.sum(np.abs(y_vals) > threshold)
                        st.write(f"Warning: Found {large_vals} extremely large values (>{threshold:.2e})")
                    y_vals = np.where(np.abs(y_vals) > threshold, np.nan, y_vals)
                
                # If too many NaNs, try point-by-point approach
                if np.sum(np.isnan(y_vals)) > 0.8 * num_points:
                    raise ValueError("Too many invalid values, trying point-by-point")
            
        except (TypeError, ValueError, AttributeError, ZeroDivisionError) as e:
            if debug:
                st.write(f"Direct evaluation failed: {str(e)}. Trying point-by-point evaluation...")
            # Fall back to point-by-point evaluation
            y_vals = np.zeros_like(x_vals, dtype=float)
            successful_evals = 0
            
            for i, x_val in enumerate(x_vals):
                try:
                    # Try with float conversion
                    val = float(f(float(x_val)))
                    if np.isfinite(val):  # Check for finite (non-inf, non-nan) values
                        y_vals[i] = val
                        successful_evals += 1
                    else:
                        y_vals[i] = np.nan
                except (TypeError, ValueError, ZeroDivisionError) as point_error:
                    if debug and i < 5:  # Show first few errors for debugging
                        st.write(f"Error at x={x_val}: {str(point_error)}")
                    # Skip points that can't be evaluated
                    y_vals[i] = np.nan
            
            if debug:
                st.write(f"Successfully evaluated at {successful_evals}/{num_points} points")
            
            # Check if we have any valid points
            if np.all(np.isnan(y_vals)):
                raise ValueError("Could not evaluate function at any point")
    except Exception as e:
        st.error(f"Error evaluating function: {str(e)}")
        return None
    
    # Create figure
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    # Plot function
    try:
        # Handle discontinuities by masking NaN values for better visualization
        x_masked = np.ma.masked_where(np.isnan(y_vals), x_vals)
        y_masked = np.ma.masked_where(np.isnan(y_vals), y_vals)
        
        # Use LaTeX representation for legend instead of str(expr)
        expr_label = sp.latex(expr)
        ax.plot(x_masked, y_masked, color=color, label=f"${expr_label}$")
    except Exception as e:
        # Fallback to simpler approach if masking fails
        try:
            ax.plot(x_vals, y_vals, color=color, label="f(x)")
            st.warning(f"Could not display proper expression in legend: {str(e)}")
        except Exception as plot_error:
            st.error(f"Error plotting function: {str(plot_error)}")
            return None
    
    # Set labels and title
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    
    # Add grid if requested
    if grid:
        ax.grid(True, linestyle='--', alpha=0.7)
    
    # Add legend if requested
    if legend:
        ax.legend()
    
    # Return figure object
    return fig

def plot_3d_function(expr, var_symbols, x_range, y_range, **kwargs):
    """
    Plot a 3D function using Plotly.
    
    Args:
        expr: SymPy expression
        var_symbols: List of SymPy symbols [x, y]
        x_range: Tuple of (min_x, max_x)
        y_range: Tuple of (min_y, max_y)
        **kwargs: Additional plotting parameters
    
    Returns:
        plotly.graph_objects.Figure: The figure object
    """
    # Get plot parameters from kwargs
    title = kwargs.get('title', '3D Function Plot')
    points = kwargs.get('points', 50)
    colorscale = kwargs.get('colorscale', 'viridis')
    opacity = kwargs.get('opacity', 0.8)
    show_contours = kwargs.get('show_contours', True)
    debug = kwargs.get('debug', False)  # Debug mode disabled by default, can be enabled in Plot Settings
    
    # Auto-adjust ranges for certain known functions to avoid numerical issues
    function_name = str(expr)
    
    # Special range adjustments for specific functions
    if "exp(-(x**2 + y**2)/2)" in function_name or "Gaussian" in function_name or "2D_Gaussian" in function_name:
        # For Gaussian, use a tighter range to show the bell curve better
        if abs(x_range[0]) > 5 or abs(x_range[1]) > 5 or abs(y_range[0]) > 5 or abs(y_range[1]) > 5:
            x_range = (-4, 4)
            y_range = (-4, 4)
            if debug:
                st.info("Adjusted range to (-4, 4) for Gaussian function to improve visualization")
    
    elif "1/(1 + exp(-x)) + 1/(1 + exp(-y))" in function_name or "Sigmoid" in function_name or "2D_Sigmoid" in function_name:
        # For Sigmoid, limit the range to avoid extreme values
        if abs(x_range[0]) > 10 or abs(x_range[1]) > 10 or abs(y_range[0]) > 10 or abs(y_range[1]) > 10:
            x_range = (-6, 6)
            y_range = (-6, 6)
            if debug:
                st.info("Adjusted range to (-6, 6) for Sigmoid function to improve visualization")
    
    elif "-x*log(y) - (1-x)*log(1-y)" in function_name or "-x*log(max(y, 1e-15)) - (1-x)*log(max(1-y, 1e-15))" in function_name or "Cross-Entropy" in function_name:
        # For Cross-Entropy, domain should be within (0,1) for both x and y
        x_range = (0.01, 0.99)
        y_range = (0.01, 0.99)
        if debug:
            st.info("Adjusted range to (0.01, 0.99) for Cross-Entropy function to avoid log(0) issues")
    
    # Special case implementations for common functions
    if function_name.lower() == "gaussian_surface" or "bivariate_gaussian" in function_name.lower() or "exp(-(x**2 + y**2)/2)" in function_name:
        try:
            if debug:
                st.write(f"Using optimized implementation for Gaussian surface function.")
                
            # Create a meshgrid of x and y values
            x_min, x_max = x_range
            y_min, y_max = y_range
            x_vals = np.linspace(x_min, x_max, points)
            y_vals = np.linspace(y_min, y_max, points)
            x_grid, y_grid = np.meshgrid(x_vals, y_vals)
            
            # Directly compute Gaussian function values with safe exponentiation
            exponent = -(x_grid**2 + y_grid**2)/2
            # Clip exponent to prevent underflow
            exponent = np.clip(exponent, -700, 700)
            z_grid = np.exp(exponent)
            
            # Create Plotly surface plot
            fig = go.Figure(data=[go.Surface(
                x=x_grid, y=y_grid, z=z_grid,
                colorscale=colorscale,
                opacity=opacity,
                contours={"z": {"show": show_contours, "usecolormap": True, "project_z": True}},
                showscale=False
            )])
            
            # Update layout for better visualization
            fig.update_layout(
                title=f"Bivariate Gaussian Surface z = e^(-(x² + y²)/2)",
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
            
            return fig
            
        except Exception as e:
            if debug:
                st.error(f"Error in Gaussian surface optimization: {str(e)}. Falling back to general method.")
                import traceback
                st.error(traceback.format_exc())
    
    elif "1/(1 + exp(-x)) + 1/(1 + exp(-y))" in function_name or "Sigmoid Surface" in function_name or "Bivariate_Sigmoid" in function_name:
        try:
            if debug:
                st.write(f"Using optimized implementation for Sigmoid surface function.")
                
            # Create a meshgrid of x and y values
            x_min, x_max = x_range
            y_min, y_max = y_range
            x_vals = np.linspace(x_min, x_max, points)
            y_vals = np.linspace(y_min, y_max, points)
            x_grid, y_grid = np.meshgrid(x_vals, y_vals)
            
            # Apply safe clipping to prevent overflow
            x_safe = np.clip(x_grid, -100, 100)
            y_safe = np.clip(y_grid, -100, 100)
            
            # Calculate sigmoid surface
            z_grid = 1/(1 + np.exp(-x_safe)) + 1/(1 + np.exp(-y_safe))
            
            # Create Plotly surface plot
            fig = go.Figure(data=[go.Surface(
                x=x_grid, y=y_grid, z=z_grid,
                colorscale=colorscale,
                opacity=opacity,
                contours={"z": {"show": show_contours, "usecolormap": True, "project_z": True}},
                showscale=False
            )])
            
            # Update layout for better visualization
            fig.update_layout(
                title=f"Sigmoid Surface z = 1/(1+e^(-x)) + 1/(1+e^(-y))",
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
            
            return fig
            
        except Exception as e:
            if debug:
                st.error(f"Error in Sigmoid surface optimization: {str(e)}. Falling back to general method.")
                import traceback
                st.error(traceback.format_exc())
    
    # Create callable function from expression for standard method
    f = expr_to_callable(expr, var_symbols)
    
    # Generate grid of x, y values
    x_min, x_max = x_range
    y_min, y_max = y_range
    x_vals = np.linspace(x_min, x_max, points)
    y_vals = np.linspace(y_min, y_max, points)
    x_grid, y_grid = np.meshgrid(x_vals, y_vals)
    
    # Compute z values
    try:
        # Initialize z grid with NaN values
        z_grid = np.full_like(x_grid, np.nan, dtype=float)
        success_count = 0  # Track successful evaluations
        
        # Try direct evaluation with a single sample point first
        try:
            sample_x = float(x_grid[0, 0])
            sample_y = float(y_grid[0, 0])
            
            if debug:
                st.write(f"Testing evaluation at point ({sample_x}, {sample_y})")
                
            sample_result = f(sample_x, sample_y)
            
            if debug:
                st.write(f"Sample result: {sample_result}")
            
            if isinstance(sample_result, (int, float, np.number)) and np.isfinite(sample_result):
                # If single point works, try matrix operations
                try:
                    # Some functions might work with array inputs
                    if debug:
                        st.write("Attempting matrix evaluation")
                    
                    result = f(x_grid, y_grid)
                    
                    if isinstance(result, np.ndarray) and np.issubdtype(result.dtype, np.number):
                        # Check for finite values and clip if needed
                        if np.all(np.isfinite(result)):
                            z_grid = result
                            if debug:
                                st.success("Matrix evaluation successful with all finite values")
                        else:
                            # If we have some infinities, clip them and continue
                            finite_mask = np.isfinite(result)
                            finite_values = result[finite_mask]
                            
                            if len(finite_values) > 0:
                                if debug:
                                    st.warning(f"Matrix has {np.sum(~finite_mask)} non-finite values out of {result.size}")
                                
                                # Find reasonable limits for the data
                                vmin, vmax = np.percentile(finite_values, [1, 99])
                                # Add margin
                                margin = (vmax - vmin) * 0.1
                                vmin -= margin
                                vmax += margin
                                
                                if debug:
                                    st.write(f"Clipping values to range [{vmin}, {vmax}]")
                                
                                # Clip to reasonable range and replace non-finite values
                                z_grid = np.clip(result, vmin, vmax)
                                z_grid[~np.isfinite(z_grid)] = np.nan
                                
                                # If too many NaNs (>80%), try point-by-point
                                if np.sum(np.isnan(z_grid)) > 0.8 * z_grid.size:
                                    if debug:
                                        st.warning("Too many NaN values after clipping")
                                    raise ValueError("Too many invalid values, trying point-by-point")
                            else:
                                if debug:
                                    st.error("Matrix result has no finite values")
                                raise ValueError("No finite values in matrix result")
                    else:
                        if debug:
                            st.error("Matrix result is not a numeric array")
                        raise TypeError("Result is not numeric array")
                except Exception as e:
                    if debug:
                        st.warning(f"Matrix evaluation failed: {str(e)}. Trying point-by-point...")
                    raise ValueError("Falling back to point-by-point evaluation")
            else:
                if debug:
                    st.error(f"Sample result is not finite: {sample_result}")
                raise TypeError("Sample result is not a finite numeric value")
        except Exception as e:
            # Process grid values point by point
            if debug:
                st.info(f"Using point-by-point evaluation due to: {str(e)}")
                # Display expression information for debugging
                st.info(f"Expression: {expr}")
                st.info(f"Expression type: {type(expr)}")
                st.info(f"Function name: {function_name}")
            
            # Determine calculation method in advance based on function type
            if ("Gaussian_Surface" in str(expr) or "Bivariate_Gaussian" in str(expr) or 
                "Gaussian" in str(expr) or "exp(-(x**2 + y**2)" in str(expr)):
                method = "gaussian"
            elif ("Bivariate_Sigmoid" in str(expr) or "Sigmoid Surface" in str(expr) or 
                  "1/(1 + exp(-x)) + 1/(1 + exp(-y))" in str(expr)):
                method = "sigmoid"
            
            if method == "gaussian" and debug:
                st.info("Will use direct Gaussian calculation for point-by-point evaluation")
            
            if method == "sigmoid" and debug:
                st.info("Will use direct Sigmoid calculation for point-by-point evaluation")
            
            for i in range(x_grid.shape[0]):
                for j in range(x_grid.shape[1]):
                    try:
                        x_val = float(x_grid[i, j])
                        y_val = float(y_grid[i, j])
                        
                        # Special handling for potential problem functions
                        if method == "gaussian":
                            # Direct calculation for Gaussian
                            exponent = -(x_val**2 + y_val**2)/2
                            # Prevent underflow by clipping extreme negative values
                            if exponent < -700:  # Prevent numerical underflow
                                result = 0.0
                            else:
                                result = np.exp(exponent)
                        elif method == "sigmoid":
                            # Direct calculation for Sigmoid
                            x_safe = max(-100, min(100, x_val))  # Clip to prevent overflow
                            y_safe = max(-100, min(100, y_val))  # Clip to prevent overflow
                            result = 1/(1 + np.exp(-x_safe)) + 1/(1 + np.exp(-y_safe))
                        else:
                            # Standard evaluation
                            result = f(x_val, y_val)
                        
                        # Check if result is finite (not inf or nan)
                        if np.isfinite(result):
                            z_grid[i, j] = result
                            success_count += 1
                    except Exception as point_error:
                        # Keep as NaN for points that can't be evaluated
                        if debug and i % 10 == 0 and j % 10 == 0:  # Limit debug output
                            st.write(f"Error at point ({x_val}, {y_val}): {str(point_error)}")
                        pass
            
            # Report success rate if in debug mode
            if debug:
                total_points = x_grid.shape[0] * x_grid.shape[1]
                st.info(f"Successfully evaluated {success_count}/{total_points} points ({success_count/total_points*100:.1f}%)")
            
            # Check if we have any valid points
            if np.all(np.isnan(z_grid)) or success_count == 0:
                raise ValueError("Could not evaluate function at any point")
            
            # If we have too few successful points, try with a different range
            if success_count < 0.05 * x_grid.size and not kwargs.get('adjusted_range', False):
                # Try with a more reasonable range
                if debug:
                    st.warning(f"Few successful evaluations ({success_count}). Trying with adjusted range...")
                
                # Mark that we've attempted a range adjustment to prevent infinite recursion
                kwargs['adjusted_range'] = True
                
                # Adjust range based on function name
                if "exp(" in function_name or "Gaussian" in function_name:
                    return plot_3d_function(expr, var_symbols, (-3, 3), (-3, 3), **kwargs)
                elif "sigmoid" in function_name.lower() or "1/(1+exp" in function_name:
                    return plot_3d_function(expr, var_symbols, (-5, 5), (-5, 5), **kwargs)
                else:
                    # Generic smaller range
                    return plot_3d_function(expr, var_symbols, (-2, 2), (-2, 2), **kwargs)
        
        # Final check for plotting viability
        valid_points = np.sum(np.isfinite(z_grid))
        if valid_points / z_grid.size < 0.05:  # Less than 5% valid points
            if not kwargs.get('adjusted_range', False):
                # Try once more with a very conservative range
                kwargs['adjusted_range'] = True
                return plot_3d_function(expr, var_symbols, (-1, 1), (-1, 1), **kwargs)
            else:
                raise ValueError(f"Too few valid points ({valid_points}/{z_grid.size}) for plotting")
            
        # Post-process z values to make sure they're within reasonable bounds
        # Replace inf/-inf with NaN
        z_grid = np.where(np.isfinite(z_grid), z_grid, np.nan)
        
        # If we still have valid points, clip to reasonable range for better visualization
        if not np.all(np.isnan(z_grid)):
            finite_z = z_grid[np.isfinite(z_grid)]
            if len(finite_z) > 0:
                # Find 1st and 99th percentiles to avoid extreme outliers
                lower, upper = np.percentile(finite_z, [1, 99])
                # Add a margin
                margin = (upper - lower) * 0.1
                # Clip to this range
                z_grid = np.clip(z_grid, lower - margin, upper + margin)
        
        if debug:
            st.success("Successfully prepared surface data for plotting")
        
    except Exception as e:
        st.error(f"Error evaluating function: {str(e)}")
        return None
    
    # Create 3D surface plot
    fig = go.Figure(data=[go.Surface(
        x=x_grid, 
        y=y_grid, 
        z=z_grid,
        colorscale=colorscale,
        opacity=opacity,
        contours={"z": {"show": show_contours, "usecolormap": True, "project_z": True}},
        showscale=False
    )])
    
    # Update layout
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title=str(var_symbols[0]),
            yaxis_title=str(var_symbols[1]),
            zaxis_title='f(x,y)',
            aspectratio=dict(x=1, y=1, z=0.8),
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    
    return fig

def plot_parametric_curve(x_expr, y_expr, t_symbol, t_range, **kwargs):
    """
    Plot a parametric curve in 2D.
    
    Args:
        x_expr: SymPy expression for x(t)
        y_expr: SymPy expression for y(t)
        t_symbol: SymPy symbol for parameter t
        t_range: Tuple of (min_t, max_t)
        **kwargs: Additional plotting parameters
    
    Returns:
        matplotlib.figure.Figure: The figure object
    """
    # Get plot parameters from kwargs
    title = kwargs.get('title', 'Parametric Curve')
    xlabel = kwargs.get('xlabel', 'x')
    ylabel = kwargs.get('ylabel', 'y')
    color = kwargs.get('color', 'blue')
    grid = kwargs.get('grid', True)
    num_points = kwargs.get('num_points', 1000)
    debug = kwargs.get('debug', False)
    fig_width = kwargs.get('fig_width', 10)
    fig_height = kwargs.get('fig_height', 6)
    
    # Debug information
    if debug:
        st.write(f"Plotting parametric curve: x(t) = {x_expr}, y(t) = {y_expr}")
    
    # Create callable functions from expressions
    x_func = expr_to_callable(x_expr, [t_symbol])
    y_func = expr_to_callable(y_expr, [t_symbol])
    
    # Generate t values
    t_min, t_max = t_range
    t_vals = np.linspace(t_min, t_max, num_points)
    
    # Compute x and y values
    try:
        # Initialize arrays with NaN values
        x_vals = np.full_like(t_vals, np.nan, dtype=float)
        y_vals = np.full_like(t_vals, np.nan, dtype=float)
        
        # Try direct evaluation first
        try:
            # Test with a single value
            test_val = float(t_min + 0.1 * (t_max - t_min))
            test_x = x_func(test_val)
            test_y = y_func(test_val)
            if debug:
                st.write(f"Test value evaluation: x({test_val}) = {test_x}, y({test_val}) = {test_y}")
            
            # Try vector evaluation
            x_result = x_func(t_vals)
            y_result = y_func(t_vals)
            
            if (isinstance(x_result, np.ndarray) and np.issubdtype(x_result.dtype, np.number) and
                isinstance(y_result, np.ndarray) and np.issubdtype(y_result.dtype, np.number)):
                x_vals = x_result
                y_vals = y_result
            else:
                raise TypeError("Result is not numeric array")
        except (TypeError, ValueError, AttributeError) as e:
            if debug:
                st.write(f"Direct evaluation failed: {str(e)}. Trying point-by-point evaluation...")
            # Fall back to point-by-point evaluation
            successful_evals = 0
            for i, t_val in enumerate(t_vals):
                try:
                    x_vals[i] = float(x_func(float(t_val)))
                    y_vals[i] = float(y_func(float(t_val)))
                    successful_evals += 1
                except (TypeError, ValueError) as point_error:
                    if debug and i < 5:
                        st.write(f"Error at t={t_val}: {str(point_error)}")
                    # Keep as NaN for points that can't be evaluated
                    pass
            
            if debug:
                st.write(f"Successfully evaluated at {successful_evals}/{num_points} points")
            
            # Check if we have any valid points
            if np.all(np.isnan(x_vals)) or np.all(np.isnan(y_vals)):
                raise ValueError("Could not evaluate functions at any point")
    except Exception as e:
        st.error(f"Error evaluating function: {str(e)}")
        return None
    
    # Create figure
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    # Plot parametric curve
    ax.plot(x_vals, y_vals, color=color)
    
    # Set labels and title
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    
    # Add grid if requested
    if grid:
        ax.grid(True, linestyle='--', alpha=0.7)
    
    # Return figure object
    return fig

def plot_polar_curve(r_expr, theta_symbol, theta_range, **kwargs):
    """
    Plot a function in polar coordinates.
    
    Args:
        r_expr: SymPy expression for r(θ)
        theta_symbol: SymPy symbol for θ
        theta_range: Tuple of (min_θ, max_θ) in radians
        **kwargs: Additional plotting parameters
    
    Returns:
        matplotlib.figure.Figure: The figure object
    """
    # Get plot parameters from kwargs
    title = kwargs.get('title', 'Polar Plot')
    color = kwargs.get('color', 'blue')
    grid = kwargs.get('grid', True)
    num_points = kwargs.get('num_points', 1000)
    debug = kwargs.get('debug', False)
    fig_size = kwargs.get('fig_size', 8)
    
    # Debug information
    if debug:
        st.write(f"Plotting polar curve: r(θ) = {r_expr}")
    
    # Create callable function from expression
    r_func = expr_to_callable(r_expr, [theta_symbol])
    
    # Generate theta values
    theta_min, theta_max = theta_range
    theta_vals = np.linspace(theta_min, theta_max, num_points)
    
    # Compute r values
    try:
        # Initialize array with NaN values
        r_vals = np.full_like(theta_vals, np.nan, dtype=float)
        
        # Try direct evaluation first
        try:
            # Test with a single value
            test_val = float(theta_min + 0.1 * (theta_max - theta_min))
            test_r = r_func(test_val)
            if debug:
                st.write(f"Test value evaluation: r({test_val}) = {test_r}")
            
            # Try vector evaluation
            r_result = r_func(theta_vals)
            if isinstance(r_result, np.ndarray) and np.issubdtype(r_result.dtype, np.number):
                r_vals = r_result
            else:
                raise TypeError("Result is not numeric array")
        except (TypeError, ValueError, AttributeError) as e:
            if debug:
                st.write(f"Direct evaluation failed: {str(e)}. Trying point-by-point evaluation...")
            # Fall back to point-by-point evaluation
            successful_evals = 0
            for i, theta_val in enumerate(theta_vals):
                try:
                    r_vals[i] = float(r_func(float(theta_val)))
                    successful_evals += 1
                except (TypeError, ValueError) as point_error:
                    if debug and i < 5:
                        st.write(f"Error at θ={theta_val}: {str(point_error)}")
                    # Keep as NaN for points that can't be evaluated
                    pass
            
            if debug:
                st.write(f"Successfully evaluated at {successful_evals}/{num_points} points")
            
            # Check if we have any valid points
            if np.all(np.isnan(r_vals)):
                raise ValueError("Could not evaluate function at any point")
    except Exception as e:
        st.error(f"Error evaluating function: {str(e)}")
        return None
    
    # Create figure with polar projection
    fig, ax = plt.subplots(figsize=(fig_size, fig_size), subplot_kw={'projection': 'polar'})
    
    # Plot polar curve
    ax.plot(theta_vals, r_vals, color=color)
    
    # Set title
    ax.set_title(title)
    
    # Add grid if requested
    if grid:
        ax.grid(True)
    
    # Return figure object
    return fig 