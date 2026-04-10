using ClassicalDFT
using Test

@testset "Physics" begin
    function η(ρb; d=3)
        factor = 1
        if d == 3
            factor = π / 6
        end
        ρb * factor
    end

    Z_hard_rods(η) = 1 / (1 - η)

    Z_PY_compressibility(η) = (1 + η + η^2) / (1 - η)^3

    function Z(functional, ρb, T)
        V = ClassicalDFT.volume(geometry(functional))
        Fexc = Fexc_func(functional)
        c1! = c1!_func(functional)
        ρ = zeros(coordinate_size(geometry(functional))) .+ ρb
        c1 = zero(ρ)
        c1!(c1, ρ, T)
        (1 - c1[1]) - Fexc(ρ, T) / (V * T * ρb)
    end

    function HR(boundary=:walls, σ=1.0)
        L = 20 * σ
        dx = 0.01 * σ
        geom = CartesianGeometry{1}(L, dx; boundary)
        functional = PercusFunctional(geom; σ)
        T, μ = 1.0, 2.0
        ρ = solve(functional; T, μ).ρ
        functional, ρ
    end

    function HS(boundary=:walls, σ=1.0; fmt_functional=RosenfeldFunctional)
        L = 20 * σ
        dz = 0.01 * σ
        geom = PlanarGeometry(L, dz; boundary)
        functional = fmt_functional(geom; σ)
        T, μ = 1.0, 3.0
        ρ = solve(functional; T, μ).ρ
        functional, ρ
    end

    function LJ(boundary=:walls, σ=1.0)
        L = 20 * σ
        dz = 0.01 * σ
        geom = PlanarGeometry(L, dz; boundary)
        functional = CompositeFunctional(geom, (RosenfeldFunctional, σ=σ), (LennardJonesMeanFieldFunctional, σ=σ))
        T, μ = 1.5, -1.0
        ρ = solve(functional; T, μ).ρ
        functional, ρ
    end

    function prepare_test_systems()
        @info "Preparing test systems"
        test_systems = Dict()
        for system in [HR, HS, LJ]
            for boundary in [:walls, :periodic]
                for σ in [1.0, 0.5]
                    println("$system: boundary=$boundary, σ=$σ")
                    test_systems[(system, boundary, σ)] = system(boundary, σ)
                end
            end
        end
        test_systems
    end

    test_systems = prepare_test_systems()

    @testset "FMT weights" begin
        using LinearAlgebra

        expectation_HR = Dict("scalar" => Dict(0 => 1.0, 1 => 1.0))
        expectation_HS = Dict("scalar" => Dict(2 => π, 3 => π/6), "vectorial" => Dict(2 => π/2))
        for (system, expectation) in [(HR, expectation_HR), (HS, expectation_HS)]
            @testset "$system" begin
                functional, ρ = test_systems[(system, :periodic, 1.0)]
                integrate = ClassicalDFT.integrate_func(geometry(functional))
                weights = functional.weights[1]
                for a in weights.linindep_keys_scalar
                    @test integrate(weights.ω[a]) ≈ expectation["scalar"][a] atol=1e-4
                end
                for a in weights.linindep_keys_vectorial
                    @test integrate(map(ω⃗ -> ω⃗[1], weights.ω⃗[a])) ≈ 0 atol=eps(10 * expectation["vectorial"][a])
                    @test integrate(map(ω⃗ -> norm(ω⃗), weights.ω⃗[a])) ≈ expectation["vectorial"][a]
                end
            end
        end
    end

    @testset "Equation of state" begin
        for (system, Z_analytic, atol) in [(HR, Z_hard_rods, 1e-10), (HS, Z_PY_compressibility, 2e-4)]
            @testset "$system" begin
                functional, ρ = test_systems[(system, :periodic, 1.0)]
                @test all(ρ .== ρ[1])
                ρb = ρ[1]
                @test ρb > 0
                d = total_dims(geometry(functional))
                @test Z(functional, ρb, 1.0) ≈ Z_analytic(η(ρ[1]; d)) atol=atol
            end
        end
    end

    @testset "Contact theorem" begin
        for (system, T, atol) in [(HR, 1.0, 2e-4), (HS, 1.0, 1e-3), (LJ, 1.5, 1e-4)]
            @testset "$system" begin
                functional_bulk, ρ_bulk = test_systems[(system, :periodic, 1.0)]
                @test all(ρ_bulk .== ρ_bulk[1])
                ρb = ρ_bulk[1]
                functional_walls, ρ_walls = test_systems[(system, :walls, 1.0)]
                zs = coordinate_axes(geometry(functional_walls))[1]
                ρ = ρ_walls[zs.>0]
                ρ_contact = ρ[1] + 0.5 * (ρ[1] - ρ[2]) # linear extrapolation to wall for better accuracy
                @test ρ_contact > 0
                @test ρ_contact ≈ ρb * Z(functional_bulk, ρb, T) atol=atol
            end
        end
    end

    @testset "Scaling invariance" begin
        for system in [HR, HS, LJ]
            @testset "$system" begin
                σ1 = 1.0
                functional1, ρ1 = test_systems[(system, :walls, σ1)]
                geom1 = geometry(functional1)
                σ2 = 0.5
                functional2, ρ2 = test_systems[(system, :walls, σ2)]
                geom2 = geometry(functional2)

                atol = 1e-7
                # unscaled coordinates and densities should not be equal
                @test_broken all(coordinate_mesh(geom1) .≈ coordinate_mesh(geom2))
                @test_broken maximum(abs, ρ1 .- ρ2) < atol
                d = total_dims(geom1)
                # scaled coordinates and densities should be equal
                @test all(coordinate_mesh(geom1) ./ σ1 .≈ coordinate_mesh(geom2) ./ σ2)
                @test maximum(abs, ρ1 .* σ1^d .- ρ2 .* σ2^d) < atol
            end
        end
    end

    @testset "Geometries" begin
        @testset "spherical vs. spherical shell" begin
            R_inner = 2
            R_outer = 10
            dr = 0.01
            T, μ = 1.0, 3.0

            spherical_shell_geom = SphericalShellGeometry(R_inner, R_outer, dr; boundary=:walls)
            functional_spherical_shell = RosenfeldFunctional(spherical_shell_geom)
            println("SphericalShell")
            ρ_spherical_shell = solve(functional_spherical_shell; T, μ).ρ

            spherical_geom = SphericalGeometry(R_outer, dr; boundary=:wall)
            Vext_solute(r) = r < R_inner ? Inf : 0
            functional_spherical_projected = RosenfeldFunctional(spherical_geom; weight_construction=:from_projected)
            functional_spherical_Fourier = RosenfeldFunctional(spherical_geom; weight_construction=:from_Fourier)
            println("Spherical")
            ρ_spherical_projected = solve(functional_spherical_projected; T, μ, Vext=Vext_solute).ρ
            println("Spherical")
            ρ_spherical_Fourier = solve(functional_spherical_Fourier; T, μ, Vext=Vext_solute).ρ

            rs_spherical_shell = coordinate_axes(spherical_shell_geom)[1]
            rs_spherical = coordinate_axes(spherical_geom)[1]
            @test maximum(abs, ρ_spherical_projected[rs_spherical.>R_inner.&&rs_spherical.<R_outer] .- ρ_spherical_shell[rs_spherical_shell.>R_inner.&&rs_spherical_shell.<R_outer]) < 1e-6
            @test maximum(abs, ρ_spherical_Fourier[rs_spherical.>R_inner.&&rs_spherical.<R_outer] .- ρ_spherical_shell[rs_spherical_shell.>R_inner.&&rs_spherical_shell.<R_outer]) < 2e-4
        end

        @testset "spherical shell vs. planar" begin
            L = 10
            dz = 0.01
            T, μ = 1.0, 3.0

            planar_geom = PlanarGeometry(L, dz; boundary=:walls)
            functional_planar = RosenfeldFunctional(planar_geom)
            println("Planar")
            ρ_planar = solve(functional_planar; T, μ).ρ

            R_inner = 1000
            R_outer = R_inner + L
            dr = dz
            spherical_shell_geom = SphericalShellGeometry(R_inner, R_outer, dr; boundary=:walls)
            functional_spherical_shell = RosenfeldFunctional(spherical_shell_geom)
            println("SphericalShell")
            ρ_spherical_shell = solve(functional_spherical_shell; T, μ).ρ

            rs_spherical_shell = coordinate_axes(spherical_shell_geom)[1]
            zs_planar = coordinate_axes(planar_geom)[1]
            # spherical shell geometry should recover planar geometry in the limit of large inner radius
            # the following tolerance is heuristic
            @test maximum(abs, ρ_planar[zs_planar .> 0 .&& zs_planar .< L] .- ρ_spherical_shell[rs_spherical_shell .> R_inner .&& rs_spherical_shell .< R_outer]) < 1e-3
        end

        @testset "3D vs. planar" begin
            L = 5
            dz = 0.01
            T, μ = 1.0, 3.0

            geom_3d = CartesianGeometry{3}([L, 2, 2], dz; boundary=[:walls, :periodic, :periodic])
            functional_3d = RosenfeldFunctional(geom_3d)
            println("3D")
            ρ_3d = solve(functional_3d; T, μ).ρ

            geom_planar = PlanarGeometry(L, dz; boundary=:walls)
            functional_planar = RosenfeldFunctional(geom_planar)
            println("planar")
            ρ_planar = solve(functional_planar; T, μ).ρ

            @test maximum(abs, ρ_planar .- ρ_3d[:,1,1]) < 2e-4
        end
    end
end
