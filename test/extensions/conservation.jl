### Prepares Tests ###

using Catalyst, Test, Logging
using OrdinaryDiffEq, SteadyStateDiffEq
using BifurcationKit, StructuralIdentifiability
import HomotopyContinuation

# Fetch test functions (defines 'f_eval').
include("../test_functions.jl")


### Stability (from stability_computation.jl) ###

# Compares each steady state's stability against the automatic-law version.
@testset "Stability computation with user conservation laws" begin
    rn = @reaction_network begin
        k1+Z, Y --> 2X
        k2, 2X --> X + Y
        k3, X + Y --> Y
        k4, X --> 0
        (kD1+X, kD2), 2Z <--> Z2
    end
    @unpack X, Y, Z, Z2 = rn
    @parameters Ztot
    u0 = [:X => 1.0, :Y => 1.0, :Z => 1.0, :Z2 => 1.0]
    ps = [:k1 => 8.0, :k2 => 2.0, :k3 => 1.0, :k4 => 1.5, :kD1 => 0.5, :kD2 => 2.0]

    laws_before = conservationlaws(rn)
    sss_auto = hc_steady_states(rn, ps; u0, show_progress = false)
    stab_auto = [steady_state_stability(ss, rn, ps) for ss in sss_auto]

    for elim in [Z, Z2]
        rn2 = set_conservationlaws(rn, [Ztot ~ Z + 2*Z2]; eliminate = [elim])

        sss = hc_steady_states(rn2, ps; u0, show_progress = false)
        @test sort(sss) ≈ sort(sss_auto)

        stab_1 = [steady_state_stability(ss, rn2, ps) for ss in sss]
        ss_jac = steady_state_jac(rn2; u0)
        stab_2 = [steady_state_stability(ss, rn2, ps; ss_jac) for ss in sss]
        @test length(stab_1) == 3
        @test count(stab_1) == 2
        @test stab_1 == stab_2
        @test stab_1[sortperm(sss)] == stab_auto[sortperm(sss_auto)]
    end

    @test isequal(conservationlaws(rn), laws_before)   # original unchanged
end

@testset "Stability with user laws" begin
    rn = @reaction_network begin
        k1+Z, Y --> 2X
        k2, 2X --> X + Y
        k3, X + Y --> Y
        k4, X --> 0
        (kD1+X, kD2), 2Z <--> Z2
    end
    @unpack k1, k2, k3, k4, kD1, kD2, X, Y, Z, Z2 = rn
    @parameters Ztot
    u0_1 = [X => 1.0, Y => 1.0, Z => 1.0, Z2 => 1.0]
    u0_2 = [:X => 1.0, :Y => 1.0, :Z => 1.0, :Z2 => 1.0]
    u0_3 = [rn.X => 1.0, rn.Y => 1.0, rn.Z => 1.0, rn.Z2 => 1.0]
    u0_4 = [1.0, 1.0, 1.0, 1.0]
    ps_1 = [k1 => 8.0, k2 => 2.0, k3 => 1.0, k4 => 1.5, kD1 => 0.5, kD2 => 2.0]
    ps_2 = [:k1 => 8.0, :k2 => 2.0, :k3 => 1.0, :k4 => 1.5, :kD1 => 0.5, :kD2 => 2.0]
    ps_3 = [rn.k1 => 8.0, rn.k2 => 2.0, rn.k3 => 1.0, rn.k4 => 1.5, rn.kD1 => 0.5, rn.kD2 => 4.0]

    for elim in (Z, Z2)
        rn2 = set_conservationlaws(rn, [Ztot ~ Z + 2*Z2]; eliminate = [elim])
        sss = hc_steady_states(rn2, ps_1; u0 = u0_1, show_progress = false)
        for u0 in [u0_1, u0_2, u0_3, u0_4], ps in [ps_1, ps_2, ps_3]
            stab_1 = [steady_state_stability(ss, rn2, ps) for ss in sss]
            ss_jac = steady_state_jac(rn2; u0 = u0)
            stab_2 = [steady_state_stability(ss, rn2, ps; ss_jac = ss_jac) for ss in sss]
            @test length(stab_1) == length(stab_2) == 3
            @test count(stab_1) == count(stab_2) == 2
        end
        @test_throws Exception steady_state_jac(rn2; u0 = [1.0, 1.0])
    end
end


### HomotopyContinuation (from homotopy_continuation.jl) ###

@testset "HC with user laws" begin
    rs = @reaction_network begin
        (k1,k2), X1 <--> X2
        (k3,k4), 2X2 + X3 <--> X2_2X3
    end
    @unpack k1, k2, k3, k4, X1, X2, X3, X2_2X3 = rs
    ps = [k1 => 1.0, k2 => 2.0, k3 => 2.0, k4 => 2.0]
    u0 = [:X1 => 2.0, :X2 => 2.0, :X3 => 2.0, :X2_2X3 => 2.0]

    ss_auto = hc_steady_states(rs, ps; u0 = u0, show_progress = false, seed = 0x000004d1)

    @parameters Atot Btot
    laws = [Atot ~ X1 + X2 + 2*X2_2X3, Btot ~ X3 + X2_2X3]
    for elim in ([X1, X3], [X2, X2_2X3])
        rs2 = set_conservationlaws(rs, laws; eliminate = elim)

        hc_ss = hc_steady_states(rs2, ps; u0 = u0, show_progress = false, seed = 0x000004d1)

        # Same steady states as with automatic laws.
        @test length(hc_ss) == length(ss_auto)
        @test sort(hc_ss) ≈ sort(ss_auto)

        # The steady state solves the original equations.
        hc_pairs = Pair.(unknowns(rs), hc_ss[1])
        @test maximum(abs.(f_eval(rs, hc_pairs, ps, 0.0))) ≈ 0.0 atol = 1e-12

        # Without 'u0' the constants cannot be computed.
        @test_throws Exception hc_steady_states(rs2, ps; show_progress = false)
    end
end



### StructuralIdentifiability ("Conserved binding pair" from structural_identifiability.jl) ###

@testset "SI with user laws" begin
    loglevel = Logging.Error
    function sym_dict(dict_in)
        dict_out = Dict{Symbol,Any}()
        for key in keys(dict_in)
            sym_key = Symbol(replace(String(Symbol(key)), "(t)" => ""))
            dict_out[sym_key] = dict_in[key]
        end
        return dict_out
    end

    rs_catalyst = @reaction_network begin
        p, 0 --> X1
        k1, X1 --> X2
        k2, X2 --> X3
        k3, X3 --> X4
        k3, X3 --> X5
        d, (X4,X5) --> 0
        (kA*X3, kD), Yi <--> Ya
    end
    @unpack X1, X2, X3, X4, k1, k2, Yi, Ya, k1, kD = rs_catalyst
    gi_1 = assess_identifiability(rs_catalyst; measured_quantities = [X1 + Yi, Ya], known_p = [k1, kD], loglevel)
    li_1 = assess_local_identifiability(rs_catalyst; measured_quantities = [X1 + Yi, Ya], known_p = [k1, kD], loglevel)

    @parameters Ytot
    for elim in (Yi, Ya)
        rs_user = set_conservationlaws(rs_catalyst, [Ytot ~ Yi + Ya]; eliminate = [elim])
        gi_2 = assess_identifiability(rs_user; measured_quantities = [X1 + Yi, Ya], known_p = [k1, kD], loglevel)
        li_2 = assess_local_identifiability(rs_user; measured_quantities = [X1 + Yi, Ya], known_p = [k1, kD], loglevel)
        @test sym_dict(gi_1) == sym_dict(gi_2)
        @test sym_dict(li_1) == sym_dict(li_2)

        correct_gi = Pair.([unknowns(rs_catalyst); parameters(rs_catalyst)], [:globally, :locally, :locally, :nonidentifiable, :nonidentifiable, :globally, :globally, :globally, :globally, :locally, :locally, :nonidentifiable, :locally, :globally])
        correct_li = Pair.([unknowns(rs_catalyst); parameters(rs_catalyst)], [1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1])
        @test issetequal(gi_2, correct_gi)
        @test issetequal(li_2, correct_li)
    end
end

# User laws must survive 'expand_registered_functions' (needs a network with a registered
# function, here 'mm')
@testset "SI: user laws survive expand_registered_functions" begin
    rs = @reaction_network begin
        (mm(X1,v,K), k2), X1 <--> X2
    end
    @unpack X1, X2 = rs
    @parameters Xtot
    rs2 = set_conservationlaws(rs, [Xtot ~ X1 + X2]; eliminate = [X2])
    rs2e = Catalyst.expand_registered_functions(rs2)
    @test isequal(map(eq -> eq.lhs, conservationlaw_constants(rs2e)), [Xtot])
end


### BifurcationKit (from bifurcation_kit.jl) ###

@testset "BK with user laws: law parameter" begin
    t = default_t()
    @parameters k1 k2
    @species X1(t) X2(t)
    rxs = [Reaction(k1, [X1], [X2]), Reaction(k2, [X2], [X1])]
    @named rs = ReactionSystem(rxs, t)
    rs = complete(rs)

    @parameters Xtot
    for elim in (X1, X2)
        rs2 = set_conservationlaws(rs, [Xtot ~ X1 + X2]; eliminate = [elim])

        u0_guess = Dict(X1 => 1.0, X2 => 1.0)
        p_start = Dict(k1 => 0.1, k2 => 0.2)
        u0 = Dict(X1 => 1.0, X2 => 1.0)
        bprob = BifurcationProblem(rs2, u0_guess, p_start, Xtot; plot_var = X1, u0)
        opts_br = ContinuationPar(p_min = 0.1, p_max = 6.0)
        bif_dia = bifurcationdiagram(bprob, PALC(), 2, opts_br, bothside = Val(true))

        X1s = getfield.(bif_dia.γ.branch, :x)
        Xtots = getfield.(bif_dia.γ.branch, :param)
        @test all(X1s ./ Xtots .≈ p_start[k2] / (p_start[k1] + p_start[k2]))
    end
end