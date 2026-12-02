#!/usr/bin/env python
# coding: utf-8

# # Exploratory Data Analysis
# ## Overview
# Analysis of employees and departments.

# In[ ]:


import numpy as np
import pandas as pd
df = pd.read_csv("data/employees.csv")
df.head()


# ## Performance Check

# In[ ]:


get_ipython().run_line_magic('timeit', 'np.mean(np.arange(1000))')

