using ClassicalDFT
using Test

@testset "Scaling" begin
    function Percus(σ=1.0)
        L = 20 * σ
        dx = 0.01 * σ
        geom = OneDimensionalGeometry(L, dx; boundary=:walls)
        functional = PercusFunctional(geom; σ)
        T, μ = 1.0, 2.0
        ρ = solve(functional; T, μ)
        geom, ρ
    end

    function Rosenfeld(σ=1.0)
        L = 20 * σ
        dz = 0.01 * σ
        geom = PlanarGeometry(L, dz; boundary=:walls)
        functional = RosenfeldFunctional(geom; σ)
        T, μ = 1.0, 3.0
        ρ = solve(functional; T, μ)
        geom, ρ
    end

    function LJ(σ=1.0)
        L = 20 * σ
        dz = 0.01 * σ
        geom = PlanarGeometry(L, dz; boundary=:walls)
        functional = CompositeFunctional(geom, (RosenfeldFunctional, σ=σ), (LennardJonesMeanFieldFunctional, σ=σ))
        T, μ = 1.5, -1.0
        ρ = solve(functional; T, μ)
        geom, ρ
    end

    for system in [Percus, Rosenfeld, LJ]
        @testset "$system" begin
            σ1 = 1.0
            geom1, ρ1 = system(σ1)
            σ2 = 0.5
            geom2, ρ2 = system(σ2)

            atol = 1e-7
            # unscaled coordinates and densities should not be equal
            @test_broken all(coordinates(geom1) .≈ coordinates(geom2))
            @test_broken maximum(abs, ρ1 .- ρ2) < atol
            d = total_dims(geom1)
            # scaled coordinates and densities should be equal
            @test all(coordinates(geom1) ./ σ1 .≈ coordinates(geom2) ./ σ2)
            @test maximum(abs, ρ1 .* σ1^d .- ρ2 .* σ2^d) < atol
        end
    end
end
