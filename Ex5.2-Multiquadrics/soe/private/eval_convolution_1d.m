function [IntExp] = eval_convolution_1d(x,y,f,iup,imd,ilow,inb,xs,ws,a,delta)
%
% compute the 1D convolution defined by int_0^1 f(y) K(x-y) dy, K(x) = 1/sqrt(x^2 + a^2)
% from finite element source y and value f(y) using P1 linear interpolation 
%
% Input : 
%
%        iup,imd,ilow,inb are index useful for iteration and location 
%        xs,ws            nodes and weights for exponential summation of kernel K(x)
%        x,y,f            target points, source points, and density value at y
% Output :
%    
%      IntExp = int_0^1 K(x-y) f(y) dy,
%
%
nx = length(x); ny = length(y);

IntExp = zeros( size(x) ); J1 = zeros(size(x)); J2 = J1; P = J1;

nexp = length(xs); ers = zeros(nexp,1); % compute error of each exp summation 

for ll=1:nexp
    
    alpha = xs(ll);
    
    J1 = zeros(size(x)); J2 = J1; P = J1;

    % the first integral J1(x_n) = sum_{ y_j <= x(n)} int_{y_{j-1}}^{y_j} K(x(n)-y) f(y) dy
    
    n1 = ny;
    n0 = find(ilow >0,1,'first');
    for j = ilow(n0):-1:2
        dyj = y(j)-y(j-1); a0 = alpha*dyj;
        
        w = x(n0)-y(j);
        if( abs(alpha)*w > 1e-3)
            
            s1 = dyj*exp(-alpha*w);
        else
            s1 = 1.0-alpha*w + (alpha*w)^2/2.0 - (alpha*w)^3/6.0;
            s1 = s1 + (alpha*w)^4/24.0 -(alpha*w)^5/120.0;
            s1 = s1*dyj;
        end
        
        t1 = s1*fun5(a0);
        t2 = s1*fun4(a0);
        J1(n0) = J1(n0) + f(j-1)*t1+ f(j)*t2;
    end
    for n =n0:(n1-1)
        J1(n+1) = J1(n)*exp(-alpha*(x(n+1)-x(n)));
        if(ilow(n+1)~=ilow(n))
            for j = (ilow(n)+1):ilow(n+1)
                dyj = y(j)-y(j-1); a0 = alpha*dyj;  % [y(j-1),y(j)]
                
                w = x(n+1)-y(j);
                if( abs(alpha)*w > 1e-3)
                    
                    s1 = dyj*exp(-alpha*w);
                else
                    s1 = 1-alpha*w + (alpha*w)^2/2.0 - (alpha*w)^3/6.0;
                    s1 = s1 + (alpha*w)^4/24.0 -(alpha*w)^5/120.0;
                    s1 = s1*dyj;
                end
                
                t1 = s1*fun5(a0);
                t2 = s1*fun4(a0);
                J1(n+1) = J1(n+1) + f(j-1)*t1+ f(j)*t2;
            end
        end
    end

    % the second part integral J2(x_n) = sum_{x_n< y_j<=1} \int_{y(j)}^{y(j+1)} K(x_n-y) f(y) dy, n = 1,...,nx

	n2 = sum( (iup>0) );
    for j = iup(n2):ny-1 % compute J2 at x(n2)
        dyj = y(j+1)-y(j); a0 = alpha*dyj;
        
        w = y(j)-x(n2);
        if( abs(alpha)*w > 1e-3)
            
            s1 = dyj*exp(-alpha*w);
        else
            s1 = 1.0-alpha*w + (alpha*w)^2/2.0 -(alpha*w)^3/6.0;
            s1 = s1 + (alpha*w)^4/24.0-(alpha*w)^5/120.0;
            s1 = s1*dyj;
        end
        
        t1 = s1*fun2(a0);
        t2 = s1*fun3(a0);
        J2(n2) = J2(n2) + f(j)*t1+ f(j+1)*t2;
    end
    for n =n2-1:-1:1
        J2(n) = J2(n+1)*exp(-alpha*(x(n+1)-x(n)));
        if(iup(n+1)~=iup(n))
            for j = iup(n):iup(n+1)-1
                dyj = y(j+1)-y(j); a0 = alpha*dyj;
                
                w = (y(j)-x(n));
                if( abs(alpha)*w > 1e-3)
                    s1 = dyj*exp(-alpha*w);
                else
                    s1 = 1-alpha*w + (alpha*w)^2/2.0 - (alpha*w)^3/6.0;
                    s1 = s1 + (alpha*w)^4/24.0 -(alpha*w)^5/120.0;
                    s1 = s1*dyj;
                end
                
                t1 = s1*fun2(a0);
                t2 = s1*fun3(a0);
                J2(n) = J2(n) + f(j)*t1+ f(j+1)*t2;
            end
        end
    end
    %
    % Compute int_{y_j}^{y_{j+1}} K(x_n-y) f(y) dy, x_n \in [y_j,y_{j+1}]
    %
    for n = 1:sum( (imd>0))
        if(imd(n) > 0)
            j = imd(n); x0 = (x(n)-y(j))/(y(j+1)-y(j)); a0 = alpha*(y(j+1)-y(j));
            P(n) = f(j+1)*fun1(a0,x0);
            P(n) = P(n) + f(j)*fun6(a0,x0);
            P(n) = P(n)*(y(j+1)-y(j));
        end
    end
    
    IntExp = IntExp + ws(ll)*(J1 + J2 + P);
    
end

%
% To compute the local correction integral int_{x-delta}^{x+delta} (K - K_{exp}) (x-y) f(y) dy 
%
Icor = zeros(size(x));
for n = 1:nx

	x0 = x(n);
	j0 = inb(n,1); j1 = inb(n,2); % [x0-delta,x0+delta] \subset [y(j0), y(j1)]
	for j = j0:(j1-1)
		y10 = y(j); y20= y(j+1); 
		f10 = f(j); f20= f(j+1); 
		y1 = max(y10,x0-delta); y2 = min(y20,x0+delta);
		f1 = (f20-f10)/(y20-y10)*(y1-y10)+f10;
		f2 = (f20-f10)/(y20-y10)*(y2-y10)+f10;

		Icor(n) = Icor(n) + int_kernel_ele(x0,y1,y2,f1,f2,a); % sum up information from kernel : 1/sqrt(x^2+a^2)
		Icor(n) = Icor(n) - int_exp_ele(x0,y1,y2,f1,f2,xs,ws);% sum up information from exp sum: (xs,ws)

	end

end


IntExp = IntExp + Icor;

end

