using StructuralIdentifiability

# Original model: all 22 parameters unknown
ode = @ODEmodel(
    G'(t) = Gin +
        Ghep / ((1 + alphaS*S(t))*(1 + kI*I(t))) -
        Sg*G(t) -
        SI0*(1 + etaS*S(t)/(KS + S(t)))*I(t)*G(t),

    I'(t) =
        sigmaG*G(t)^2/(alphaG + G(t)^2) *
        (1 + gammaS*S(t)/(KGLP + S(t)))*B(t) -
        di*I(t),

    B'(t) =
        (A*w^4/(w^4 + (G(t) - Gc)^4) -
         d0 + rhoS*S(t)/(Kbeta + S(t)))*B(t),

    S'(t) =
        PS/(1 + cG*G(t)) - kS*S(t),

    y(t) = G(t)
)

# Five parameters predicted to become identifiable
targets = [PS, alphaS, KS, KGLP, SI0]

println("Original model:")
result_original = assess_local_identifiability(
    ode;
    funcs_to_check = targets
)
display(result_original)

# Fix three parameters at Table 2 values
ode_fixed = set_parameter_values(
    ode,
    Dict(
        Kbeta => 100,
        kI => 1//20,
        sigmaG => 86400
    )
)

println("\nModel with three fixed parameters:")
result_fixed = assess_local_identifiability(
    ode_fixed;
    funcs_to_check = targets
)
display(result_fixed)

# Check all remaining unknown parameters
println("\nAll remaining parameters:")
result_all = assess_local_identifiability(
    ode_fixed;
    funcs_to_check = ode_fixed.parameters
)
display(result_all)
