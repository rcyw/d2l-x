import numpy as np
import sympy as sp
from sympy import symbols, lambdify, sympify, parse_expr
import streamlit as st
import math
import re

def parse_expression(expr_str, variables=None):
    """
    Parse a mathematical expression string into a SymPy expression.
    
    Args:
        expr_str (str): The expression string to parse
        variables (list, optional): List of variable symbols to use
        
    Returns:
        tuple: (parsed expression, success flag, error message if any)
    """
    if variables is None:
        variables = [symbols('x'), symbols('y'), symbols('z')]
    
    # Import SymPy for special functions
    import sympy as sp
    
    # Special handling for machine learning and statistical functions
    if len(variables) >= 2:
        x, y = variables[0], variables[1]
        
        # Bivariate Gaussian function (bell-shaped surface)
        if expr_str.strip() == "exp(-(x^2 + y^2)/2)" or expr_str.strip() == "Gaussian" or expr_str.strip() == "Gaussian_Surface" or expr_str.strip() == "Bivariate_Gaussian":
            return sp.exp(-(x**2 + y**2)/2), True, ""
        
        # Sigmoid surface (sum of two sigmoid functions)
        if expr_str.strip() == "1/(1+exp(-x)) + 1/(1+exp(-y))" or expr_str.strip() == "Sigmoid Surface" or expr_str.strip() == "Bivariate_Sigmoid":
            return 1/(1 + sp.exp(-x)) + 1/(1 + sp.exp(-y)), True, ""
        
        # ReLU Surface (special handling, avoid max/Max case sensitivity)
        if expr_str.strip() == "max(0, x) + max(0, y)" or expr_str.strip() == "Max(0, x) + Max(0, y)" or expr_str.strip() == "ReLU Surface":
            return sp.Max(0, x) + sp.Max(0, y), True, ""
        
        # Cross-entropy loss function with epsilon handling
        if expr_str.strip() == "-x*log(y) - (1-x)*log(1-y)" or expr_str.strip() == "Cross-Entropy":
            # Use max function to avoid log(0)
            epsilon = sp.sympify("1e-15")
            return -x * sp.log(sp.Max(y, epsilon)) - (1-x) * sp.log(sp.Max(1-y, epsilon)), True, ""
    
    # Special case handling for 1D functions
    if len(variables) == 1:  # Only for functions with a single variable
        x = variables[0]
        
        # 1D Gaussian function (normal distribution PDF)
        if expr_str.strip() == "e^(-(x^2)/2) / sqrt(2*pi)" or expr_str.strip() == "1D_Gaussian":
            return (1 / sp.sqrt(2 * sp.pi)) * sp.exp(-(x**2) / 2), True, ""
        
        # 1D Sigmoid function
        if expr_str.strip() == "1 / (1 + e^(-x))" or expr_str.strip() == "Sigmoid":
            return 1 / (1 + sp.exp(-x)), True, ""
        
        # Exponential function
        if expr_str.strip() == "e^x" or expr_str.strip() == "Exponential Growth":
            return sp.exp(x), True, ""
    
    # Other common predefined functions
    function_map = {
        "ReLU": lambda x: sp.Max(0, x),
        # Softmax is actually a multivariate function: exp(x_i)/sum(exp(x_j))
        # This is a single-variable visualization version, similar to the sigmoid function
        "Softmax": lambda x: sp.exp(x) / (sp.exp(x) + 1),  # This better reflects the characteristics of Softmax
        "Tanh": lambda x: sp.tanh(x),
    }
    
    # Check if the expression is one of our predefined functions
    for func_name, func_lambda in function_map.items():
        if expr_str.strip() == func_name:
            x = variables[0]
            return func_lambda(x), True, ""
    
    try:
        # Replace common functions and constants with their proper form
        expr_str = expr_str.replace("^", "**")
        
        # Make sure pi is treated as a constant
        expr_str = expr_str.replace("pi", "sp.pi")
        
        # Handle sqrt properly
        expr_str = expr_str.replace("sqrt", "sp.sqrt")
        
        # Handle common mathematical functions, note that max is specially handled to Max (uppercase)
        for func in ["sin", "cos", "tan", "exp", "log", "ln", "min", "abs"]:
            expr_str = expr_str.replace(f"{func}(", f"sp.{func}(")
        
        # Special handling for Max function (different case)
        expr_str = expr_str.replace("max(", "sp.Max(")
        
        # Replace e^ notation with exp
        expr_str = re.sub(r'e\*\*\((.*?)\)', r'sp.exp(\1)', expr_str)
        expr_str = re.sub(r'e\^\((.*?)\)', r'sp.exp(\1)', expr_str)
        expr_str = re.sub(r'e\^(.*?)(?=[\+\-\*\/\)]|$)', r'sp.exp(\1)', expr_str)
        
        # Parse the expression with SymPy's context
        # Create a namespace with SymPy functions and constants
        namespace = {'sp': sp}
        for var in variables:
            namespace[str(var)] = var
            
        # Add variable symbols to namespace for evaluation
        expr = parse_expr(expr_str, local_dict=namespace)
        return expr, True, ""
    except Exception as e:
        return None, False, f"Error parsing expression: {str(e)}"

def expr_to_callable(expr, variables, use_numpy=True):
    """
    Convert a SymPy expression to a callable function.
    
    Args:
        expr: The SymPy expression
        variables: List of SymPy symbols representing variables
        use_numpy (bool): Whether to use numpy functions
        
    Returns:
        callable: A function that can be called with numerical values
    """
    # Import symbol values for constants like pi, e, etc.
    import sympy as sp
    import numpy as np
    from sympy import pi, E
    
    # Get string representation for expression matching
    expr_str = str(expr)
    
    # Check if this is a bivariate Gaussian function (bell-shaped surface)
    if len(variables) == 2:
        expr_str_lower = expr_str.lower()
        
        # Bivariate Gaussian function detection
        is_gaussian = (
            "exp(-(x**2 + y**2)/2)" in expr_str or 
            "exp(-(x**2)*(1/2) - (y**2)*(1/2))" in expr_str or 
            "gaussian_surface" in expr_str_lower or
            "bivariate_gaussian" in expr_str_lower or
            (expr_str.startswith("exp(") and "x**2" in expr_str and "y**2" in expr_str)
        )
        
        if is_gaussian:
            if use_numpy:
                def gaussian_2d(x, y):
                    # Handle both scalar and array inputs
                    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
                        # Convert to numpy arrays if they aren't already
                        x_arr = np.asarray(x)
                        y_arr = np.asarray(y)
                        
                        # Calculate safely
                        exponent = -(x_arr**2 + y_arr**2)/2
                        # Prevent underflow
                        exponent = np.clip(exponent, -700, 700)
                        return np.exp(exponent)
                    else:
                        # Scalar calculation
                        exponent = -(x**2 + y**2)/2
                        # Prevent underflow
                        if exponent < -700:
                            return 0.0
                        return np.exp(exponent)
                return gaussian_2d
            else:
                import math
                def gaussian_2d_math(x, y):
                    # Scalar calculation only for math module
                    exponent = -(x**2 + y**2)/2
                    # Prevent underflow
                    if exponent < -700:
                        return 0.0
                    return math.exp(exponent)
                return gaussian_2d_math
                
        # Bivariate Sigmoid function detection
        is_sigmoid = (
            "1/(1 + exp(-x)) + 1/(1 + exp(-y))" in expr_str or 
            "sigmoid surface" in expr_str_lower or 
            "bivariate_sigmoid" in expr_str_lower or
            (expr_str.startswith("1/(1 + exp(-") and "1/(1 + exp(-" in expr_str)
        )
        
        if is_sigmoid:
            if use_numpy:
                def sigmoid_2d(x, y):
                    # Handle both scalar and array inputs
                    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
                        # Convert to numpy arrays if they aren't already
                        x_arr = np.asarray(x)
                        y_arr = np.asarray(y)
                        
                        # Apply safe clipping to prevent overflow
                        x_safe = np.clip(x_arr, -100, 100)
                        y_safe = np.clip(y_arr, -100, 100)
                        
                        # Calculate sigmoid values
                        return 1/(1 + np.exp(-x_safe)) + 1/(1 + np.exp(-y_safe))
                    else:
                        # Scalar calculation with safety bounds
                        x_safe = max(-100, min(100, x))
                        y_safe = max(-100, min(100, y))
                        return 1/(1 + np.exp(-x_safe)) + 1/(1 + np.exp(-y_safe))
                return sigmoid_2d
            else:
                import math
                def sigmoid_2d_math(x, y):
                    # Scalar calculation with safety bounds
                    x_safe = max(-100, min(100, x))
                    y_safe = max(-100, min(100, y))
                    return 1/(1 + math.exp(-x_safe)) + 1/(1 + math.exp(-y_safe))
                return sigmoid_2d_math
                
        # Cross-entropy loss function detection
        is_cross_entropy = (
            "-x*log(Max(y, " in expr_str and "log(Max(1 - y, " in expr_str or
            "cross-entropy" in expr_str_lower
        )
        
        if is_cross_entropy:
            if use_numpy:
                def cross_entropy(x, y):
                    # Handle both scalar and array inputs
                    epsilon = 1e-15  # Small value to prevent log(0)
                    
                    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
                        # Convert to arrays
                        x_arr = np.asarray(x)
                        y_arr = np.asarray(y)
                        
                        # Clip values to avoid numerical issues
                        y_safe = np.clip(y_arr, epsilon, 1.0 - epsilon)
                        
                        # Calculate cross-entropy
                        return -x_arr * np.log(y_safe) - (1.0 - x_arr) * np.log(1.0 - y_safe)
                    else:
                        # Scalar calculation
                        y_safe = max(epsilon, min(1.0 - epsilon, y))
                        return -x * np.log(y_safe) - (1.0 - x) * np.log(1.0 - y_safe)
                return cross_entropy
            else:
                import math
                def cross_entropy_math(x, y):
                    # Scalar calculation
                    epsilon = 1e-15
                    y_safe = max(epsilon, min(1.0 - epsilon, y))
                    return -x * math.log(y_safe) - (1.0 - x) * math.log(1.0 - y_safe)
                return cross_entropy_math
    
    # Single variable function handling (for functions with just one variable)
    if len(variables) == 1:
        expr_str_lower = expr_str.lower()
        
        # Exponential function detection
        if expr_str == "exp(x)" or (expr_str.startswith("exp(") and expr_str.endswith(")")):
            if use_numpy:
                return lambda x: np.exp(x)
            else:
                import math
                return lambda x: math.exp(x)
        
        # Gaussian function detection (normal distribution PDF)
        if "exp(-x**2/2)" in expr_str and "sqrt(2*pi)" in expr_str:
            if use_numpy:
                return lambda x: np.exp(-np.power(x, 2) / 2) / np.sqrt(2 * np.pi)
            else:
                import math
                return lambda x: math.exp(-x**2 / 2) / math.sqrt(2 * math.pi)
        
        # Sigmoid function detection (univariate)
        if ("1/(1 + exp(-" in expr_str and not "1/(1 + exp(-x)) + 1/(1 + exp(-y))" in expr_str) or "sigmoid" in expr_str_lower:
            if use_numpy:
                return lambda x: 1 / (1 + np.exp(-np.clip(x, -100, 100)))
            else:
                import math
                return lambda x: 1 / (1 + math.exp(-max(-100, min(100, x))))
                
    # Two-dimensional Gaussian function
    if "exp(-(x**2 + y**2)/2)" in expr_str or expr_str == "exp(-(x**2 + y**2)/2)" or "Gaussian_Surface" in expr_str or "Bivariate_Gaussian" in expr_str:
        if use_numpy:
            def gaussian_2d(x, y):
                # Use np.clip to prevent extreme values
                exponent = -(np.power(x, 2) + np.power(y, 2)) / 2
                # Prevent underflow by clipping extreme negative values
                exponent = np.clip(exponent, -700, 700)  # prevent numerical issues
                return np.exp(exponent)
            return gaussian_2d
        else:
            import math
            def gaussian_2d_math(x, y):
                # Use min/max to prevent extreme values
                exponent = -(x**2 + y**2) / 2
                # Prevent underflow by clipping extreme negative values
                exponent = max(-700, min(700, exponent))  # prevent numerical issues
                return math.exp(exponent)
            return gaussian_2d_math
    
    # Two-dimensional Sigmoid Surface
    if expr_str == "1/(1 + exp(-x)) + 1/(1 + exp(-y))" or "Bivariate_Sigmoid" in expr_str or "Sigmoid Surface" in expr_str:
        if use_numpy:
            def sigmoid_2d(x, y):
                # Clip inputs to prevent overflow
                x_safe = np.clip(x, -100, 100)
                y_safe = np.clip(y, -100, 100)
                return 1/(1 + np.exp(-x_safe)) + 1/(1 + np.exp(-y_safe))
            return sigmoid_2d
        else:
            import math
            def sigmoid_2d_math(x, y):
                # Clip inputs to prevent overflow
                x_safe = max(-100, min(100, x))
                y_safe = max(-100, min(100, y))
                return 1/(1 + math.exp(-x_safe)) + 1/(1 + math.exp(-y_safe))
            return sigmoid_2d_math
    
    # Cross-Entropy loss function - handle log(0) cases
    if "-x*log(y) - (1-x)*log(1-y)" in expr_str:
        if use_numpy:
            def cross_entropy(x, y):
                # Add small epsilon to prevent log(0)
                epsilon = 1e-15
                y_safe = np.clip(y, epsilon, 1 - epsilon)
                return -x * np.log(y_safe) - (1 - x) * np.log(1 - y_safe)
            return cross_entropy
        else:
            import math
            def cross_entropy_math(x, y):
                # Add small epsilon to prevent log(0)
                epsilon = 1e-15
                y_safe = max(epsilon, min(1 - epsilon, y))
                return -x * math.log(y_safe) - (1 - x) * math.log(1 - y_safe)
            return cross_entropy_math
    
    # ReLU Surface - support two ways of writing
    if "max(0, x) + max(0, y)" in expr_str or "Max(0, x) + Max(0, y)" in expr_str or "ReLU Surface" in expr_str:
        if use_numpy:
            return lambda x, y: np.maximum(0, x) + np.maximum(0, y)
        else:
            return lambda x, y: max(0, x) + max(0, y)
    
    # Define a replacement function to handle numerical evaluation
    def safe_callable(*args):
        try:
            # Try direct evaluation with lambdify
            if use_numpy:
                func = lambdify(variables, expr, "numpy")
            else:
                func = lambdify(variables, expr, "math")
            
            # If input is a scalar, try to evaluate directly
            if all(isinstance(arg, (int, float, np.number)) for arg in args):
                return func(*args)
            # If input is an array, try to evaluate element-wise
            elif any(isinstance(arg, np.ndarray) for arg in args):
                # For array inputs, we'll manually handle them
                is_array_input = any(isinstance(arg, np.ndarray) for arg in args)
                if is_array_input:
                    # Get the shape from the first array argument
                    for arg in args:
                        if isinstance(arg, np.ndarray):
                            shape = arg.shape
                            break
                    
                    # For array input but scalar processing
                    result = np.empty(shape)
                    
                    # Use meshgrid for multiple dimensions if needed
                    if len(args) > 1 and all(isinstance(arg, np.ndarray) for arg in args):
                        # Flatten arrays for iteration
                        flat_args = [arg.flatten() for arg in args]
                        for i in range(len(flat_args[0])):
                            point_args = [arg[i] for arg in flat_args]
                            try:
                                result.flat[i] = func(*point_args)
                            except:
                                result.flat[i] = np.nan
                    else:
                        # Single array processing
                        arrays = []
                        scalar_args = []
                        array_idx = -1
                        
                        # Separate arrays and scalars
                        for i, arg in enumerate(args):
                            if isinstance(arg, np.ndarray):
                                arrays.append(arg)
                                array_idx = i
                            else:
                                scalar_args.append(arg)
                        
                        # Process the array
                        if array_idx >= 0:
                            array = args[array_idx]
                            for i in range(len(array)):
                                try:
                                    # Construct arguments with the current array element
                                    point_args = list(args)
                                    point_args[array_idx] = array[i]
                                    result[i] = func(*point_args)
                                except:
                                    result[i] = np.nan
                    
                    return result
            
            # If we made it here, just try the original function
            return func(*args)
        except Exception as e:
            # If lambdify fails, fall back to direct numeric substitution
            try:
                if len(args) != len(variables):
                    raise ValueError(f"Expected {len(variables)} arguments, got {len(args)}")
                
                # Create a substitution dictionary
                subs_dict = {var: val for var, val in zip(variables, args)}
                
                # Add special constants to the substitution if they're in the expression
                expr_str = str(expr)
                if 'pi' in expr_str:
                    subs_dict[sp.pi] = np.pi if use_numpy else math.pi
                if 'E' in expr_str or 'e^' in expr_str:
                    subs_dict[sp.E] = np.e if use_numpy else math.e
                
                # Perform the substitution and evaluate numerically
                result = float(expr.subs(subs_dict).evalf())
                return result
            except Exception as inner_e:
                # If all else fails, raise the original error
                raise RuntimeError(f"Failed to evaluate expression: {str(e)}") from inner_e
    
    return safe_callable

def add_to_history(expr_str):
    """
    Add an expression to the session history.
    
    Args:
        expr_str (str): Expression string to add to history
    """
    # Check if expression is valid and not empty
    if not expr_str or expr_str.strip() == "":
        return
        
    if "history" not in st.session_state:
        st.session_state.history = []
    
    # Add to history if not already present
    if expr_str not in st.session_state.history:
        st.session_state.history.append(expr_str)
        # Keep only the most recent expressions
        if len(st.session_state.history) > 10:
            st.session_state.history.pop(0)

def get_predefined_expressions(category):
    """
    Get a list of predefined expressions based on category.
    
    Args:
        category (str): Category of expressions (high_school, college, ml)
        
    Returns:
        dict: Dictionary of expression names and their string representations
    """
    expressions = {
        "high_school": {
            "Quadratic Function": "x^2 + 2*x + 1",
            "Sine Wave": "sin(x)",
            "Exponential Growth": "e^x",
            "Logarithmic Function": "log(x)",
            "Circle (Upper)": "sqrt(1 - x^2)",
            "Circle (Lower)": "-sqrt(1 - x^2)",
        },
        "college": {
            "Gaussian": "e^(-(x^2)/2) / sqrt(2*pi)",
            "Sigmoid": "1 / (1 + e^(-x))",
            "Bessel Function": "besselj(0, x)",
            "Ellipse": "sqrt(1 - (x^2/4))*2",
            "Wave Equation": "sin(3*x)",
        },
        "parametric": {
            "Circle": {
                "x": "cos(t)",
                "y": "sin(t)"
            },
            "Lissajous Curve": {
                "x": "sin(3*t)",
                "y": "sin(2*t)"
            },
            "Spiral": {
                "x": "t*cos(t)",
                "y": "t*sin(t)"
            },
            "Wave Equation": {
                "x": "t",
                "y": "sin(3*t - 2)"
            }
        },
        "polar": {
            "Circle": "1",
            "Cardioid": "1 + cos(theta)",
            "Rose (n=3)": "cos(3*theta)",
            "Spiral": "0.5*theta",
            "Limacon": "0.5 + cos(theta)"
        }
    }
    
    return expressions.get(category, {})

def get_recommended_range(function_name, category=""):
    """
    Get recommended x and y ranges for specific functions.
    
    Args:
        function_name (str): Name of the function
        category (str): Category of the function
        
    Returns:
        tuple: ((x_min, x_max), (y_min, y_max)) recommended ranges
    """
    # Default ranges
    default_range = (-10, 10)
    
    # Function-specific ranges
    function_ranges = {
        # High school functions
        "Paraboloid": ((-5, 5), (-5, 5)),
        "Sine Surface": ((-2*np.pi, 2*np.pi), (-2*np.pi, 2*np.pi)),
        "Cone": ((-5, 5), (-5, 5)),
        "Ripple": ((-10, 10), (-10, 10)),
        "Logarithmic Function": ((0.1, 10), (0.1, 10)),
        "Circle (Upper)": ((-1, 1), (-1, 1)),
        "Circle (Lower)": ((-1, 1), (-1, 1)),
        
        # College functions
        "Saddle": ((-3, 3), (-3, 3)),
        "Sombrero": ((-20, 20), (-20, 20)),
        "Wave": ((-2*np.pi, 2*np.pi), (-2*np.pi, 2*np.pi)),
        "Multi-wave": ((-2*np.pi, 2*np.pi), (-2*np.pi, 2*np.pi)),
        "Ellipse": ((-2,2),(-2,2)),
        
        # Machine learning functions
        "Gaussian": ((-5, 5), (-5, 5)),  # Standard normal distribution range
        "Rosenbrock": ((-2, 2), (-2, 2)),  # Common optimization test function range
        "Himmelblau": ((-5, 5), (-5, 5)),  # Common optimization test function range
        "Cross-Entropy": ((0.01, 0.99), (0.01, 0.99)),  # Domain constraints for log
        "MSE Loss": ((-2, 2), (-2, 2)),  # Squared error is best viewed close to the target
        "L1 Loss": ((-2, 2), (-2, 2)),  # Absolute error is best viewed close to the target
        "ReLU Surface": ((-5, 5), (-5, 5)),  # Activation function common range
        "Sigmoid Surface": ((-10, 10), (-10, 10)),  # Activation function common range
        "Beale Function": ((-4.5, 4.5), (-4.5, 4.5)),  # Optimization test function range
        
        # Common functions
        "sin(x) + sin(y)": ((-2*np.pi, 2*np.pi), (-2*np.pi, 2*np.pi)),
        "cos(x) * sin(y)": ((-2*np.pi, 2*np.pi), (-2*np.pi, 2*np.pi)),
        "x^2 + y^2": ((-5, 5), (-5, 5)),
        "x^3 + y^3": ((-5, 5), (-5, 5)),
        "x^2 - y^2": ((-5, 5), (-5, 5)),
        "exp(x) + exp(y)": ((-2, 2), (-2, 2)),
        "log(x^2 + y^2 + 1)": ((-5, 5), (-5, 5)),
        "sin(sqrt(x^2 + y^2))": ((-10, 10), (-10, 10)),
        "1/(1 + x^2 + y^2)": ((-5, 5), (-5, 5))
    }
    
    # Check for exact matches
    if function_name in function_ranges:
        return function_ranges[function_name]
    
    # Check for functions containing certain keywords
    if "sin" in function_name and "cos" in function_name:
        return ((-2*np.pi, 2*np.pi), (-2*np.pi, 2*np.pi))
    elif "sin" in function_name or "cos" in function_name or "tan" in function_name:
        return ((-2*np.pi, 2*np.pi), (-2*np.pi, 2*np.pi))
    elif "exp" in function_name:
        return ((-3, 3), (-3, 3))
    elif "log" in function_name:
        return ((0.1, 5), (0.1, 5))
    elif "gaussian" in function_name.lower() or "normal" in function_name.lower():
        return ((-5, 5), (-5, 5))
    elif "sigmoid" in function_name.lower():
        return ((-10, 10), (-10, 10))
    elif "relu" in function_name.lower():
        return ((-5, 5), (-5, 5))
    elif "square" in function_name.lower() or "^2" in function_name:
        return ((-5, 5), (-5, 5))
    
    # Check category-specific defaults
    if category == "high_school":
        return ((-5, 5), (-5, 5))
    elif category == "college":
        return ((-10, 10), (-10, 10))
    elif category == "ml":
        return ((-5, 5), (-5, 5))
    
    # Default range if no specific recommendation
    return (default_range, default_range) 