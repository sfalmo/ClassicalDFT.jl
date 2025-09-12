using ClassicalDFT
using Test
using StaticArrays

@testset "Convolutions" begin
    @testset "1D" begin
        using ClassicalDFT: conv_1d_direct, conv_1d_fft

        dz = 0.01
        L = 10
        zs = dz/2:dz:L
        R1 = 1.0
        fs = zero(zs)
        fs[zs.<R1] .= 1.0
        fs[zs.≈R1] .= 0.5
        R2 = 0.7
        gs = zero(zs)
        gs[zs.<R2] .= 1.0
        gs[zs.≈R2] .= 0.5

        @test all(conv_1d_direct(fs, gs, dz) .≈ conv_1d_fft(fs, gs, dz))
    end

    @testset "spherical" begin
        R = 10
        dr = 0.01
        geom = SphericalGeometry(R, dr)
        rs = geom.rs

        R1 = 1.0
        fs = zero(rs)
        fs[rs.<R1] .= 1.0
        fs[rs.≈R1] .= 0.5
        f⃗s = reinterpret(SVector{1,eltype(fs)}, copy(fs))

        R2 = 0.7
        gs = zero(rs)
        gs[rs.<R2] .= 1.0
        gs[rs.≈R2] .= 0.5

        @testset "forward-backward transform" begin
            using ClassicalDFT: fft_spherical, ifft_spherical

            result = ifft_spherical(fft_spherical(fs, rs), rs)
            @test maximum(abs, result .- fs) < 1e-14

            result = ifft_spherical(fft_spherical(f⃗s, rs), rs)
            diff = reinterpret(eltype(fs), result .- f⃗s)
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
            result = conv_func(geom)(fs, gs)
            diff = reference .- result
            @test maximum(abs, diff) < 1e-4
        end
    end

    @testset "spherical shell" begin
        using LinearAlgebra
        using ClassicalDFT: weight_functions_radial, weight_functions_projected, conv_spherical, conv_spherical_shell

        dr = 0.01
        R = 10
        rs = dr/2:dr:R

        fs = zero(rs)
        fs[rs.<4.5] .= 1.0
        fs[rs.<1.3] .= 0.0

        ω, ω⃗ = weight_functions_radial(rs, dr; weight_construction=:from_projected)
        ω̄, ω̄⃗ = weight_functions_projected(rs, dr)

        @test maximum(abs, conv_spherical(fs, ω[2], rs) .- conv_spherical_shell(fs, ω̄[2], rs)) < 1e-13
        # some numerical inaccuracies are expected for the vectorial cases, the following are heuristic bounds
        @test maximum(norm, conv_spherical(fs, ω⃗[2], rs) .- conv_spherical_shell(fs, ω̄⃗[2], rs)) < 0.0002
        f⃗s = reinterpret(SVector{1,eltype(fs)}, fs)
        @test maximum(norm, conv_spherical(f⃗s, ω⃗[2], rs) .- conv_spherical_shell(f⃗s, ω̄⃗[2], rs)) < 0.0001
    end
end
