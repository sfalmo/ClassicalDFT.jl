using ClassicalDFT
using Test
using StaticArrays

@testset "Convolutions" begin
    @testset "1D" begin
        using ClassicalDFT: conv1d_direct, conv1d_fft

        dz = 0.01
        L = 10
        zs = dz/2:dz:L
        R1 = 1.0
        f = zero(zs)
        f[zs.<R1] .= 1.0
        f[zs.≈R1] .= 0.5
        R2 = 0.7
        g = zero(zs)
        g[zs.<R2] .= 1.0
        g[zs.≈R2] .= 0.5

        @test all(conv1d_direct(f, g, dz) .≈ conv1d_fft(f, g, dz))
    end

    @testset "spherical" begin
        R = 10
        dr = 0.01
        geom = SphericalGeometry(R, dr)
        rs = coordinates(geom)

        R1 = 1.0
        f = zero(rs)
        f[rs.<R1] .= 1.0
        f[rs.≈R1] .= 0.5
        f⃗ = reinterpret(SVector{1,eltype(f)}, copy(f))

        R2 = 0.7
        g = zero(rs)
        g[rs.<R2] .= 1.0
        g[rs.≈R2] .= 0.5

        @testset "forward-backward transform" begin
            using ClassicalDFT: fft_spherical, ifft_spherical

            result = ifft_spherical(fft_spherical(f, rs), rs)
            @test maximum(abs, result .- f) < 1e-14

            result = ifft_spherical(fft_spherical(f⃗, rs), rs)
            diff = reinterpret(eltype(f), result .- f⃗)
            @test maximum(abs, diff[rs.<0.1]) < 1e-2
            @test maximum(abs, diff[rs.>0.1 .&& rs.<1.0]) < 1e-5
            @test maximum(abs, diff[rs.>1.0]) < 1e-7
        end

        @testset "sphere intersection" begin
            function sphere_intersection(d; R1=1.0, R2=1.0)
                if R1 < R2
                    error("R1 must be larger than R2")
                end
                if d <= R1 - R2
                    return 4π / 3 * R2^3
                end
                if d >= R1 + R2
                    return 0
                end
                (π * (R1 + R2 - d)^2 * (d^2 + 2 * d * R2 - 3 * R2^2 + 2 * d * R1 + 6 * R2 * R1 - 3 * R1^2)) / (12 * d)
            end

            reference = sphere_intersection.(rs; R1, R2)
            result = conv_func(geom)(f, g)
            diff = reference .- result
            @test maximum(abs, diff) < 1e-4
        end
    end

    @testset "spherical shell" begin
        using LinearAlgebra
        using ClassicalDFT: get_weight_functions, conv_spherical, conv_spherical_shell

        dr = 0.01
        R = 10
        rs = dr/2:dr:R

        f = zero(rs)
        f[rs.<4.5] .= 1.0
        f[rs.<1.3] .= 0.0

        ω, ω⃗ = get_weight_functions(:radial_from_projected, rs, dr)
        ω̄, ω̄⃗ = get_weight_functions(:projected, rs, dr)

        @test maximum(abs, conv_spherical(f, ω[2], rs) .- conv_spherical_shell(f, ω̄[2], rs)) < 1e-13
        # some numerical inaccuracies are expected for the vectorial cases, the following are heuristic bounds
        @test maximum(norm, conv_spherical(f, ω⃗[2], rs) .- conv_spherical_shell(f, ω̄⃗[2], rs)) < 0.0002
        f⃗ = reinterpret(SVector{1,eltype(f)}, f)
        @test maximum(norm, conv_spherical(f⃗, ω⃗[2], rs) .- conv_spherical_shell(f⃗, ω̄⃗[2], rs)) < 0.0001
    end
end
