from django.contrib import admin
from django.urls import path, include
from django.shortcuts import redirect

urlpatterns = [
    path('admin/', admin.site.urls),
    path('analyze/', include('resume_app.urls')),
  # Your app routes
    path('', lambda request: redirect('analyze/')),      # Redirect root to analyze
]
