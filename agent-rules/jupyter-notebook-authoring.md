# Jupyter Notebook 编写规则

## 核心原则

### Cell 类型使用原则

1. **Markdown Cell**: 用于独立的文档内容、章节说明、学习要点总结
2. **Code Cell**: 用于代码实现和与计算过程紧密相关的输出
3. **禁止使用 Raw Cell**: 兼容性问题，在某些环境下无法正确渲染

### 输出方式原则

1. **禁止使用 `print()`**: 必须使用 `IPython.display` 模块
2. **数学公式独立显示**: 使用 `display(Latex())` 而非嵌入在 Markdown 中
3. **中文输出**: 所有用户可见文字使用中文

## ✅ 正确示例 (Good Cases)

### 1. Cell 类型的正确使用

#### ✅ 独立 Markdown Cell - 适用于复杂文档内容

```markdown
### 学习要点总结

**1. 不等式基本性质**

- 加法性质：两边同时加减同一个数，不等号方向不变
- 乘法性质：乘除正数不等号方向不变，乘除负数不等号方向改变

**2. 求解步骤**

- 去分母、去括号
- 移项、合并同类项
- 系数化为 1（注意正负号）

### 学习建议

1. **多做练习**：不等式需要大量练习来熟练掌握
2. **注重理解**：理解不等式性质的几何意义
```

#### ✅ Code Cell 中的简单输出

```python
def solve_linear_inequality(expr_str, inequality_type):
    # 计算过程...

    display(Markdown("**求解过程：**"))  # ✅ 简单标题
    display(Latex(f"$${sp.latex(inequality)}$$"))

    display(Markdown("**解：**"))  # ✅ 简单标题
    if solution == sp.S.Reals:
        display(Markdown("所有实数"))  # ✅ 简短状态
    else:
        display(Latex(f"$$x \\in {sp.latex(solution)}$$"))

    return solution
```

### 2. 输出格式的正确使用

#### ✅ 函数定义显示

```python
display(Markdown("**函数:**"))
display(Latex(f"$$f(x) = {sp.latex(f_expr)}$$"))
```

#### ✅ 导数计算显示

```python
display(Markdown("**一阶导数:**"))
display(Latex(f"$$f'(x) = {sp.latex(f_prime)}$$"))

# 带推导过程
display(Markdown("**求导过程:**"))
display(Latex(f"$$\\frac{{d}}{{dx}}[{sp.latex(original_func)}] = {sp.latex(derivative)}$$"))
```

#### ✅ 积分计算显示

```python
display(Markdown("**积分结果:**"))
display(Latex(f"$$\\int {sp.latex(integrand)} \\, dx = {sp.latex(result)} + C$$"))

# 定积分
display(Latex(f"$$\\int_{{a}}^{{b}} {sp.latex(func)} \\, dx = {sp.latex(result)}$$"))
```

#### ✅ 标准导入和设置

```python
from IPython.display import display, Markdown, Latex
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

# 设置 SymPy 显示
sp.init_printing()
```

### 3. Cell 组织结构

#### ✅ 推荐的逻辑顺序

```
Cell 1 (markdown): ## 理论介绍
Cell 2 (code):     代码实现 + display 输出
Cell 3 (markdown): ### 结果分析
Cell 4 (code):     可视化 + display 输出
Cell 5 (markdown): ### 总结
```

## ❌ 错误示例 (Bad Cases)

### 1. Cell 类型的错误使用

#### ❌ 在 Code Cell 中使用复杂 Markdown

```python
# ❌ 错误：复杂文档内容不应该在代码cell中
display(Markdown("""
### 学习要点总结

**1. 不等式基本性质**
- 加法性质：两边同时加减同一个数，不等号方向不变
- 乘法性质：乘除正数不等号方向不变，乘除负数不等号方向改变

**2. 线性不等式求解步骤**
- 去分母、去括号
- 移项、合并同类项

### 学习建议
1. **多做练习**：不等式需要大量练习来熟练掌握
2. **注重理解**：理解不等式性质的几何意义
"""))
```

#### ❌ 使用 Raw Cell

```json
// ❌ 错误：不要使用 raw cell
{
  "cell_type": "raw",
  "metadata": {},
  "source": ["这种格式在某些环境下无法正确渲染"]
}
```

### 2. 输出格式的错误使用

#### ❌ 使用 print() 输出

```python
# ❌ 错误：禁止使用 print()
print("不要这样输出")
print(f"函数: f(x) = {expr}")
print(f"导数: f'(x) = {derivative}")
```

#### ❌ 数学公式嵌入在 Markdown 中

```python
# ❌ 错误：数学公式不应该嵌入在 Markdown 中
display(Markdown(f"**函数:** f(x) = {f_expr}"))
display(Markdown(f"**一阶导数:** f'(x) = {f_prime}"))
```

#### ❌ 图表标签使用复杂表达式

```python
# ❌ 错误：避免在图表标签中使用复杂表达式
plt.plot(x_vals, y_vals, label=f"f(x) = {complex_expr}")
```

## 判断标准

### 使用独立 Markdown Cell 的标准

- 内容超过 2-3 行
- 包含多个层级的结构（标题、子标题、列表）
- 主要目的是文档说明而非计算过程的一部分
- 内容相对独立，不依赖于特定的计算结果

### 使用 Code Cell 中 display() 的标准

- 单行或简短的标识性文字
- 与计算过程紧密相关的说明
- 动态生成的内容（包含变量）
- 简单的状态或结果描述

## 技术实现规范

### 必须使用的导入

```python
from IPython.display import display, Markdown, Latex
import sympy as sp
```

### 数学公式的标准模式

| 类型     | 格式                                                       |
| -------- | ---------------------------------------------------------- |
| 函数定义 | `$$f(x) = {sp.latex(expr)}$$`                              |
| 导数     | `$$f'(x) = {sp.latex(derivative)}$$`                       |
| 积分     | `$$\int {sp.latex(func)} \, dx = {sp.latex(result)} + C$$` |
| 极限     | `$$\lim_{x \to a} {sp.latex(expr)} = {result}$$`           |
| 方程组   | `$$\begin{cases} ... \end{cases}$$`                        |

### 语言规范

- 用户可见文字：中文
- 代码注释：中文
- 变量名：英文
- 数学公式：标准 LaTeX 语法

## 质量检查清单

### Cell 类型检查

- [ ] 文本说明使用 `markdown` cell
- [ ] 代码使用 `code` cell
- [ ] 没有使用 `raw` cell

### 内容组织检查

- [ ] 复杂文档内容使用独立 Markdown cell
- [ ] 简单过程输出使用代码 cell 中的 `display()`
- [ ] 没有在代码 cell 中使用过长的 Markdown 内容

### 输出格式检查

- [ ] 导入了 `IPython.display`
- [ ] 使用 `display()` 而非 `print()`
- [ ] 数学公式使用 `Latex()` 和 `sp.latex()`

### 数学公式检查

- [ ] 函数定义格式正确
- [ ] 导数格式正确
- [ ] 积分格式正确
- [ ] 极限格式正确

## 迁移指南

### 从 print() 迁移到 display()

**错误方式：**

```python
print(f"函数: f(x) = {expr}")
print(f"导数: f'(x) = {derivative}")
```

**正确方式：**

```python
display(Markdown("**函数:**"))
display(Latex(f"$$f(x) = {sp.latex(expr)}$$"))
display(Markdown("**导数:**"))
display(Latex(f"$$f'(x) = {sp.latex(derivative)}$$"))
```

### 从复杂 display(Markdown()) 迁移到独立 Markdown Cell

**迁移步骤：**

1. 识别代码 cell 中的复杂 Markdown 内容
2. 创建新的 Markdown cell
3. 将复杂内容移动到新 cell 中
4. 在原代码 cell 中只保留简单标题

## 实际应用示例

### 完整的函数分析流程

```python
def analyze_function(f_expr, x_symbol):
    """函数分析示例"""
    # 计算导数
    f_prime = diff(f_expr, x_symbol)
    f_double_prime = diff(f_prime, x_symbol)

    # 标准输出格式
    display(Markdown("**函数分析:**"))
    display(Latex(f"$$f(x) = {sp.latex(f_expr)}$$"))
    display(Markdown("**一阶导数:**"))
    display(Latex(f"$$f'(x) = {sp.latex(f_prime)}$$"))
    display(Markdown("**二阶导数:**"))
    display(Latex(f"$$f''(x) = {sp.latex(f_double_prime)}$$"))

    # 求驻点
    critical_points = solve(f_prime, x_symbol)
    display(Markdown("**驻点:**"))
    for cp in critical_points:
        display(Latex(f"$$x = {sp.latex(cp)}$$"))

    return f_prime, f_double_prime, critical_points
```

### 积分计算示例

```python
def demonstrate_integration(func, x_symbol):
    """积分计算示例"""
    # 计算积分
    integral_result = integrate(func, x_symbol)

    # 标准输出
    display(Markdown("**积分计算:**"))
    display(Latex(f"$$\\int {sp.latex(func)} \\, dx = {sp.latex(integral_result)} + C$$"))

    # 验证（求导）
    verification = diff(integral_result, x_symbol)
    display(Markdown("**验证（求导）:**"))
    display(Latex(f"$$\\frac{{d}}{{dx}}[{sp.latex(integral_result)}] = {sp.latex(verification)}$$"))

    return integral_result
```

遵循这些规范可以确保 notebook 在不同平台和环境下都能提供一致、专业的数学公式显示效果，同时保持良好的内容组织结构。
