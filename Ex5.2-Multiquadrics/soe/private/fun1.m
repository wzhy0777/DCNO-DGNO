function  y= fun1(a0,x0)
if( real(a0)<0 ) 
	disp('error in negative exponent')
end
if(abs(a0) >1e-3)

 y = ( exp(-a0*x0)-(1.0+a0)*exp(-a0*(1.0-x0))+2.0*x0*a0 )/a0^2;

else

y = 0.5+1.0/6.0*(-2.0+3*x0-2*x0^3)*a0 + 1.0/24.0*(3.0-8*x0+6*x0^2)*a0^2;
y = y + 1.0/120.0*(-4+x0*(15-2*x0*(10-5*x0+x0^3)))*a0^3 ;
y = y + 1.0/720.0*( 5 + x0*(-24+5*x0*(9-8*x0+3*x0^2)))*a0^4;

end
end


