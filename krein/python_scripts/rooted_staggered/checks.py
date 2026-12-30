"""Window of the Goldstone-taste hairpin e in which the I=0 pair is complex. M_eta - M_pi = n e."""
import itertools, numpy as np, sympy as sp
n,k,e=sp.symbols('n kappa e',real=True)
A=sp.Matrix([[-2*n*k,-k],[k+2*e,2*n*e]])
disc=sp.factor(A.trace()**2/4-A.det()); print("disc/4 =",disc,"; n=1/2 roots e/kappa:",sp.solve(disc.subs({n:sp.Rational(1,2),k:1}),e))
