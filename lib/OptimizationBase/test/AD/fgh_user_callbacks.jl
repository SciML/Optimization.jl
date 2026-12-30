using OptimizationBase, ForwardDiff, Test

@testset "fgh uses supplied callbacks" begin
    for iip in (true, false), (has_grad, has_hess) in ((true, false), (false, true), (true, true))
        @testset "iip=$iip grad=$has_grad hess=$has_hess" begin
            grad_calls = Ref(0)
            hess_calls = Ref(0)
            f(x, p) = p * x[1]^3
            grad! = (G, x, p) -> (grad_calls[] += 1; G[1] = 10p)
            hess! = (H, x, p) -> (hess_calls[] += 1; H[1, 1] = 20p)
            grad = (x, p) -> (grad_calls[] += 1; [10p])
            hess = (x, p) -> (hess_calls[] += 1; reshape([20p], 1, 1))
            ad = AutoForwardDiff()
            optf = OptimizationFunction{iip}(
                f, ad; grad = has_grad ? (iip ? grad! : grad) : nothing,
                hess = has_hess ? (iip ? hess! : hess) : nothing
            )
            fi = OptimizationBase.instantiate_function(optf, [1.0], ad, 2.0; fgh = true)
            @test grad_calls[] == 0
            @test hess_calls[] == 0
            for (n, p) in enumerate((2.0, 4.0))
                if iip
                    G, H = zeros(1), zeros(1, 1)
                    y = n == 1 ? fi.fgh(G, H, [1.0]) : fi.fgh(G, H, [1.0], p)
                else
                    y, G, H = n == 1 ? fi.fgh([1.0]) : fi.fgh([1.0], p)
                end
                @test y == p
                @test G == [has_grad ? 10p : 3p]
                @test H == reshape([has_hess ? 20p : 6p], 1, 1)
                @test grad_calls[] == (has_grad ? n : 0)
                @test hess_calls[] == (has_hess ? n : 0)
            end
        end
    end
end
