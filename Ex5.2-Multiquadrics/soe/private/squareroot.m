%
% Implements the square root method for model reduction, or
% the reduction of sum-of-poles approximation
%
function [wn, pn, bound] = squareroot(w,p,errbnd)
[A,B,C]=rat2mod(w,p);
% use the square root method for model reduction
[Ahat,Bhat,Chat,bound]=squareroot0(A,B,C,errbnd);

[wn,pn]=mod2rat(Ahat,Bhat,Chat);
end
%    
%
%
function [Ahat,Bhat,Chat,bound] = squareroot0(A,B,C,errbnd)
%
% squareroot method for model reduction
% G(z)=C(zI-A)^{-1}B ------> Ghat(z)=Chat(zI-Ahat)^{-1}Bhat
% errbnd is the specified precision
% bound =2*(sigma_{k+1)+ ... +sigma_n) is the estimated bound
%
Rr=lyapchol(A,B);
Lr=Rr';

Ro=lyapchol(A',C');
Lo=Ro';

[U,S,V]=svd(Lo'*Lr);

H=diag(diag(S).^(-1/2));

% sigma contains Hankel singular values of the transfer 
% function G(z)
sigma=diag(S);
% k is the number of poles in the reduced model
k=sum(sigma>errbnd*sigma(1));

% bound is the theorectical bound for the L_/infty norm
% of the approximation error, see Glover's paper
bound=2*sum((sigma<errbnd).*sigma);


H=H(:,1:k);

SL=Lo*U*H;
SR=Lr*V*H;

Ahat=SL'*A*SR;
Bhat=SL'*B;
Chat=C*SR;

end
%
%
%
function [A,B,C]=rat2mod(w,p)
%
% convert a rational function with sum-of-poles form to
% the standard form used in model reduction
% G(z)= \sum w_i/(z-p_i)  ---->   G(z)=C(zI-A)^{-1}B
%
A=diag(p);
B=sqrt(w);
C=B.';

end
%
%
%
function [w,p]=mod2rat(A,B,C)
%
% convert a rational function with the standard form used in 
% model reduction to sum-of-poles form.
% w,p are nx1 complex column vectors, A,B,C are nxn, nx1, 1xn 
% complex matrices, respectively.
% G(z)=C(zI-A)^{-1}B ------> G(z)= \sum w_i/(z-p_i) 
%
[V,D]=eig(A);

p=diag(D);

Ct=C*V;
Bt=V\B;

w=(Ct.').*Bt;

end
