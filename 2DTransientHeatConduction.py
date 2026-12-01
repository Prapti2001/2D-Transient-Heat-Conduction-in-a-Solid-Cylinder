#!/usr/bin/env python
# coding: utf-8

# In[28]:


import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import factorized

# Physical properties
R = 0.025
alpha = 1e-5
k = 20
Ti = 300
Tinf = 20

h1 = 300
h2 = 50

# Grid
Nr = 20
Ntheta = 40

dr = R / Nr
dtheta = 2*np.pi / Ntheta

t_max = 1.0


def FTCS(Fo,h1,h2):

    dt = Fo * dr**2 / alpha
    nt = round(t_max / dt)

    # Initial temperature
    T = np.ones((Nr + 1, Ntheta)) * Ti

    # Time marching
    for n in range(nt):

        T_old = T.copy()

        # Interior
        for i in range(1, Nr):
            for j in range(Ntheta):

                jp = (j + 1) % Ntheta
                jm = (j - 1) % Ntheta

                T[i,j] = T_old[i,j] + Fo * (
                    T_old[i+1,j] - 2*T_old[i,j] + T_old[i-1,j]
                    + (T_old[i+1,j] - T_old[i-1,j])/(2*i)
                    + (T_old[i,jp] - 2*T_old[i,j] + T_old[i,jm])
                      /(i**2 * dtheta**2)
                )

        # Centre
        T[0,:] = T_old[0,:] + 4*Fo*(T_old[1,:] - T_old[0,:])

        # Outer surface
        for j in range(Ntheta):

            jp = (j + 1) % Ntheta
            jm = (j - 1) % Ntheta

            if j < Ntheta/2:
                h = h1
            else:
                h = h2

            T[Nr,j] = T_old[Nr,j] + alpha*dt * (
                2*(T_old[Nr-1,j] - T_old[Nr,j])/dr**2
                - 2*h*(T_old[Nr,j] - Tinf)/(k*dr)
                - h*(T_old[Nr,j] - Tinf)/(k*R)
                + (T_old[Nr,jp] - 2*T_old[Nr,j] + T_old[Nr,jm])
                  /(R**2*dtheta**2)
            )

    return T, dt, nt

T, dt, nt = FTCS(0.008, 200, 200)

print("Final time =", nt*dt)
print("Maximum temperature =", np.max(T))
print("Minimum temperature =", np.min(T))    


# In[13]:


Fo_values = [0.010, 0.012, 0.0125, 0.013, 0.014]

print("Fo       dt          Steps       Tmin        Tmax")

for Fo in Fo_values:

    T, dt, nt = FTCS(Fo, 300, 50)

    print(f"{Fo:.4f}   {dt:.6f}   {nt:6d}   "
          f"{np.min(T):.4f}   {np.max(T):.4f}")


# In[14]:


from scipy.special import j0, j1
from scipy.optimize import brentq

Bi = 0.25

def analytical_solution(r, t):

    Fo = alpha * t / R**2

    # Find eigenvalues
    roots = []
    x = np.linspace(0.01, 50, 5000)

    for a, b in zip(x[:-1], x[1:]):

        f_a = a*j1(a) - Bi*j0(a)
        f_b = b*j1(b) - Bi*j0(b)

        if f_a * f_b < 0:
            root = brentq(
                lambda lam: lam*j1(lam) - Bi*j0(lam),
                a, b
            )
            roots.append(root)

    # Series solution
    theta = 0

    for lam in roots:

        C = 2*j1(lam) / (lam * (j0(lam)**2 + j1(lam)**2))

        theta += C * np.exp(-lam**2 * Fo) * j0(lam*r/R)

    return Tinf + (Ti - Tinf) * theta



# In[7]:


Fo_values = [0.002, 0.004, 0.006, 0.008, 0.010]

print("Fo       dt          Max Error")

for Fo in Fo_values:

    T, dt, nt = FTCS(Fo, 200, 200)

    t = nt * dt

    # Analytical temperature at every radial grid point
    T_exact = np.zeros(Nr + 1)

    for i in range(Nr + 1):
        r = i * dr
        T_exact[i] = analytical_solution(r, t)

    # Compare analytical solution with the 2D numerical field
    error = np.max(np.abs(T - T_exact[:, None]))

    print(f"{Fo:.4f}   {dt:.6f}   {error:.6f}")


# In[21]:


import time

Fo_values = [0.002, 0.004, 0.006, 0.008, 0.010]

print("Fo       dt          Steps       Time (s)")

for Fo in Fo_values:

    start = time.time()

    T, dt, nt = FTCS(Fo, 200, 200)

    end = time.time()

    print(f"{Fo:.4f}   {dt:.6f}   {nt:6d}   {end-start:.4f}")


# In[15]:


# Validation: symmetric case

Fo_time_values = [0.01, 0.02, 0.04]
r_values = [0, 0.25*R, 0.5*R, 0.75*R, R]

print("Fo_R    r/R     FTCS       Analytical    Error")

for Fo_R in Fo_time_values:

    # Convert Fourier number to physical time
    t_max = Fo_R * R**2 / alpha

    # Run FTCS up to this time
    T, dt, nt = FTCS(0.008, 200, 200)

    t = nt * dt
    Fo_actual = alpha * t / R**2

    for r in r_values:

        i = round(r / dr)

        T_num = T[i, 0]
        T_exact = analytical_solution(r, t)

        error = abs(T_num - T_exact)

        print(f"{Fo_actual:.4f}   {r/R:.2f}    "
              f"{T_num:.4f}     {T_exact:.4f}      {error:.6f}")


# In[24]:


t_max=1.0
def BTCS(Fo, h1, h2):

    dt = Fo * dr**2 / alpha
    nt = int(t_max / dt)

    T = np.ones((Nr + 1, Ntheta)) * Ti

    for n in range(nt):

        T_old = T.copy()
        T = T_old.copy()

        # Gauss-Seidel iterations
        for iteration in range(10000):

            T_previous = T.copy()

            # Interior points
            for i in range(1, Nr):
                for j in range(Ntheta):

                    jp = (j + 1) % Ntheta
                    jm = (j - 1) % Ntheta

                    aE = Fo * (1 + 1/(2*i))
                    aW = Fo * (1 - 1/(2*i))
                    aN = Fo / (i**2 * dtheta**2)
                    aP = 1 + 2*Fo + 2*aN

                    T[i,j] = (
                        T_old[i,j]
                        + aE*T[i+1,j]
                        + aW*T[i-1,j]
                        + aN*T[i,jp]
                        + aN*T[i,jm]
                    ) / aP

            # Centre
            T[0,:] = (
                T_old[0,:] + 4*Fo*T[1,:]
            ) / (1 + 4*Fo)

            # Outer surface
            for j in range(Ntheta):

                jp = (j + 1) % Ntheta
                jm = (j - 1) % Ntheta

                if j < Ntheta/2:
                    h = h1
                else:
                    h = h2

                A = Fo / (Nr**2 * dtheta**2)

                D = (
                    1
                    + 2*Fo
                    + 2*Fo*h*dr/k
                    + Fo*h*dr**2/(k*R)
                    + 2*A
                )

                B = (
                    Fo*2*h*dr*Tinf/k
                    + Fo*h*dr**2*Tinf/(k*R)
                )

                T[Nr,j] = (
                    T_old[Nr,j]
                    + 2*Fo*T[Nr-1,j]
                    + A*(T[Nr,jp] + T[Nr,jm])
                    + B
                ) / D

            # Check convergence
            if np.max(np.abs(T - T_previous)) < 1e-6:
                break

    return T, dt, nt

T_BTCS, dt, nt = BTCS(0.05, 200, 200)

print("Final time =", nt*dt)
print("Maximum temperature =", np.max(T_BTCS))
print("Minimum temperature =", np.min(T_BTCS))


# In[29]:


Fo_values = [0.05, 0.1, 0.2]

print("Fo       dt          Final Time      Tmin        Tmax")

for Fo in Fo_values:

    T_BTCS, dt, nt = BTCS(Fo, 200, 200)

    print(f"{Fo:.3f}    {dt:.6f}    {nt*dt:.4f}      "
          f"{np.min(T_BTCS):.4f}    {np.max(T_BTCS):.4f}")


# In[ ]:





# In[31]:


import time

Fo_values = [0.05, 0.10, 0.20]

print("Fo       dt          Steps       Time (s)")

for Fo in Fo_values:

    start = time.time()

    T_BTCS, dt, nt = BTCS(Fo, 200, 200)

    end = time.time()

    print(f"{Fo:.3f}    {dt:.6f}   {nt:6d}    {end-start:.4f}")


# In[33]:


Fo_time_values = [0.01, 0.02, 0.04]
r_values = [0, 0.25*R, 0.5*R, 0.75*R, R]

print("Fo_R    r/R     BTCS       Analytical    Error")

for Fo_R in Fo_time_values:

    t_max = Fo_R * R**2 / alpha

    T_BTCS, dt, nt = BTCS(0.05, 200, 200)

    t = nt * dt
    Fo_actual = alpha * t / R**2

    for r in r_values:

        i = round(r / dr)

        T_num = T_BTCS[i, 0]
        T_exact = analytical_solution(r, t)

        error = abs(T_num - T_exact)

        print(f"{Fo_actual:.4f}   {r/R:.2f}    "
              f"{T_num:.4f}     {T_exact:.4f}      {error:.6f}")


# In[17]:


from scipy.sparse import lil_matrix
from scipy.sparse.linalg import factorized

def Crank_Nicolson(Fo, h1, h2):

    # Thermal conductivity
    k_cond = k

    # Time step
    dt = Fo * dr**2 / alpha
    nt = round(t_max / dt)

    # Make final time exactly t_max
    dt = t_max / nt
    Fo = alpha * dt / dr**2

    # Total number of unknowns
    N = (Nr + 1) * Ntheta

    # CN matrices
    A = lil_matrix((N, N))
    B = lil_matrix((N, N))

    # Known boundary contribution
    c = np.zeros(N)

    # =====================================================
    # BUILD A AND B MATRICES
    # =====================================================

    for i in range(Nr + 1):

        for j in range(Ntheta):

            row = i*Ntheta + j

            jp = (j + 1) % Ntheta
            jm = (j - 1) % Ntheta

            # -------------------------------------------------
            # CENTRE
            # -------------------------------------------------

            if i == 0:

                row1 = Ntheta + j

                A[row, row] = 1 + 2*Fo
                A[row, row1] = -2*Fo

                B[row, row] = 1 - 2*Fo
                B[row, row1] = 2*Fo

            # -------------------------------------------------
            # INTERIOR
            # -------------------------------------------------

            elif i < Nr:

                aE = Fo * (1 + 1/(2*i))
                aW = Fo * (1 - 1/(2*i))
                aTheta = Fo / (i**2 * dtheta**2)

                aP = 2*Fo + 2*aTheta

                rowE = (i + 1)*Ntheta + j
                rowW = (i - 1)*Ntheta + j
                rowN = i*Ntheta + jp
                rowS = i*Ntheta + jm

                # New time level
                A[row, row] = 1 + aP/2

                A[row, rowE] = -aE/2
                A[row, rowW] = -aW/2
                A[row, rowN] = -aTheta/2
                A[row, rowS] = -aTheta/2

                # Old time level
                B[row, row] = 1 - aP/2

                B[row, rowE] = aE/2
                B[row, rowW] = aW/2
                B[row, rowN] = aTheta/2
                B[row, rowS] = aTheta/2

            # -------------------------------------------------
            # OUTER SURFACE
            # -------------------------------------------------

            else:

                if j < Ntheta/2:
                    h = h1
                else:
                    h = h2

                rowW = (Nr - 1)*Ntheta + j
                rowN = Nr*Ntheta + jp
                rowS = Nr*Ntheta + jm

                Atheta = Fo / (Nr**2 * dtheta**2)

                C = h*dr/k_cond
                D = h*dr**2/(k_cond*R)

                # New time level
                A[row, row] = (
                    1
                    + Fo
                    + Fo*C
                    + 0.5*Fo*D
                    + Atheta
                )

                A[row, rowW] = -Fo

                A[row, rowN] = -0.5*Atheta
                A[row, rowS] = -0.5*Atheta

                # Old time level
                B[row, row] = (
                    1
                    - Fo
                    - Fo*C
                    - 0.5*Fo*D
                    - Atheta
                )

                B[row, rowW] = Fo

                B[row, rowN] = 0.5*Atheta
                B[row, rowS] = 0.5*Atheta

                # Tinf contribution
                c[row] = (
                    2*Fo*C*Tinf
                    + Fo*D*Tinf
                )

    # =====================================================
    # CONVERT MATRICES AND FACTORIZE A
    # =====================================================

    A = A.tocsc()
    B = B.tocsr()

    solve_A = factorized(A)

    # =====================================================
    # INITIAL CONDITION
    # =====================================================

    T = np.ones(N) * Ti

    # =====================================================
    # TIME MARCHING
    # =====================================================

    for n in range(nt):

        b = B @ T + c

        T = solve_A(b)

    # Convert vector back to 2D field
    T = T.reshape((Nr + 1, Ntheta))

    return T, dt, nt


# =====================================================
# SINGLE CN TEST
# =====================================================

t_max = 1.0

T_CN, dt, nt = Crank_Nicolson(0.05, 200, 200)

print("Final time =", nt*dt)
print("Maximum temperature =", np.max(T_CN))
print("Minimum temperature =", np.min(T_CN))


# In[ ]:





# In[58]:


import time

Fo_values = [0.05, 0.10, 0.20]

print("Fo       dt          Steps       Time (s)")

for Fo in Fo_values:

    start = time.time()

    T_CN, dt, nt = Crank_Nicolson(Fo, 200, 200)

    end = time.time()

    print(f"{Fo:.3f}    {dt:.6f}    {nt:5d}       {end-start:.4f}")


# In[59]:


T_asym, dt, nt = Crank_Nicolson(0.05, 300, 50)

print("Final time =", nt * dt)
print("Maximum temperature =", np.max(T_asym))
print("Minimum temperature =", np.min(T_asym))


# In[60]:


times = [0.1, 0.5, 1.0, 2.0]

print("Time      T_surface_min      T_surface_max")

for t in times:

    t_max = t

    T_asym, dt, nt = Crank_Nicolson(0.05, 300, 50)

    surface = T_asym[Nr, :]

    print(f"{t:.1f}       "
          f"{np.min(surface):.4f}            "
          f"{np.max(surface):.4f}")


# In[9]:


# CN validation: symmetric case

R = 0.025
Fo_time_values = [0.01, 0.02, 0.04]
r_values = [0, 0.25*R, 0.5*R, 0.75*R, R]

print("Fo_R    r/R     CN       Analytical    Error")

for Fo_R in Fo_time_values:

    # Convert dimensionless time to physical time
    t_max = Fo_R * R**2 / alpha

    # Run CN with symmetric boundary conditions
    T, dt, nt = Crank_Nicolson(0.008, 200, 200)

    t = nt * dt

    # Actual Fourier number based on radius
    Fo_actual = alpha * t / R**2

    for r in r_values:

        i = round(r / dr)

        T_num = T[i, 0]
        T_exact = analytical_solution(r, t)

        error = abs(T_num - T_exact)

        print(f"{Fo_actual:.4f}   {r/R:.2f}    "
              f"{T_num:.4f}     {T_exact:.4f}      {error:.6f}")


# In[63]:


import matplotlib.pyplot as plt

times = [0.1, 0.5, 1.0, 2.0]

plt.figure()

for t in times:

    t_max = t

    T_asym, dt, nt = Crank_Nicolson(0.05, 300, 50)

    surface = T_asym[Nr, :]

    plt.plot(np.linspace(0, 360, Ntheta), surface, label=f"t = {t} s")

plt.xlabel("Theta (degrees)")
plt.ylabel("Surface Temperature (°C)")
plt.title("Surface Temperature T(R, theta, t)")
plt.legend()
plt.grid()

plt.show()


# In[68]:


times = [100, 200, 300, 400, 500]

print("Time (s)    Surface ΔT (°C)")

for t in times:

    t_max = t

    T_test, dt, nt = Crank_Nicolson(0.20, 300, 50)

    surface = T_test[Nr, :]

    delta_T = np.max(surface) - np.min(surface)

    print(f"{t:8.1f}    {delta_T:.6f}")


# In[22]:


t_values = np.arange(400, 501, 10)

print("Time (s)    Surface ΔT (°C)")

for t in t_values:

    t_max = t

    T_test, dt, nt = Crank_Nicolson(0.20, 300, 50)

    surface = T_test[Nr, :]

    delta_T = np.max(surface) - np.min(surface)

    print(f"{t:8.1f}    {delta_T:.6f}")


# In[21]:


t_max = 470.0

T_test, dt, nt = Crank_Nicolson(0.20, 300, 50)

surface = T_test[Nr, :]

j_hot = np.argmax(surface)
j_cold = np.argmin(surface)

theta_hot = j_hot * dtheta
theta_cold = j_cold * dtheta

print("Hot surface temperature =", surface[j_hot])
print("Hot location theta =", theta_hot, "rad")

print("Cold surface temperature =", surface[j_cold])
print("Cold location theta =", theta_cold, "rad")

print("Surface Delta T =", surface[j_hot] - surface[j_cold])


# In[10]:


# Part D: check approach to steady state

times = [1000, 1500, 2000]

print("Time (s)    Surface ΔT (°C)")

for t in times:

    t_max = t

    T_test, dt, nt = Crank_Nicolson(0.20, 300, 50)

    surface = T_test[Nr, :]

    delta_T = np.max(surface) - np.min(surface)

    print(f"{t:8.1f}    {delta_T:.6f}")


# In[31]:


# =====================================================
# PART E: ACCURACY COMPARISON
# FTCS vs BTCS vs Crank-Nicolson
# =====================================================

Fo_values = [0.002, 0.004, 0.006, 0.008, 0.010]

r_values = [0, 0.25*R, 0.5*R, 0.75*R, R]

print("Fo_R     FTCS Error     BTCS Error     CN Error")
print("-"*50)

for Fo_R in Fo_values:

    # Same physical final time for all schemes
    t_max = Fo_R * R**2 / alpha

    # ---------------- FTCS ----------------
    T_FTCS, dt_F, nt_F = FTCS(Fo_R, 200, 200)
    t_F = nt_F * dt_F

    error_F = 0.0

    for r in r_values:
        i = round(r / dr)

        T_num = T_FTCS[i, 0]
        T_exact = analytical_solution(r, t_F)

        error_F = max(error_F, abs(T_num - T_exact))

    # ---------------- BTCS ----------------
    T_BTCS, dt_B, nt_B = BTCS(Fo_R, 200, 200)
    t_B = nt_B * dt_B

    error_B = 0.0

    for r in r_values:
        i = round(r / dr)

        T_num = T_BTCS[i, 0]
        T_exact = analytical_solution(r, t_B)

        error_B = max(error_B, abs(T_num - T_exact))

    # ---------------- CN ----------------
    T_CN, dt_C, nt_C = Crank_Nicolson(Fo_R, 200, 200)
    t_C = nt_C * dt_C

    error_C = 0.0

    for r in r_values:
        i = round(r / dr)

        T_num = T_CN[i, 0]
        T_exact = analytical_solution(r, t_C)

        error_C = max(error_C, abs(T_num - T_exact))

    print(f"{Fo_R:0.4f}     {error_F:10.6f}     "
          f"{error_B:10.6f}     {error_C:10.6f}")


# In[20]:


plt.figure()

plt.plot(times, delta_T_values, 'o-')
plt.axhline(5, linestyle='--', label='5°C criterion')

plt.xlabel("Time (s)")
plt.ylabel("Surface temperature difference, ΔT (°C)")
plt.title("Decay of surface temperature difference")
plt.legend()
plt.grid()

plt.show()

