import os
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from models import db, User
from werkzeug.security import generate_password_hash

# Import forecasting libraries
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Non-interactive backend
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import GridSearchCV, LeaveOneOut
import io
import base64

app = Flask(__name__)
app.config['SECRET_KEY'] = 'phosphate_mining_secret_key'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///mining.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)
login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

def get_forecasting_plot(input_water_usage=None):
    # Load data (simulated reuse of existing logic)
    try:
        data = pd.read_csv("phosphate_data.csv")
    except:
        return None, "Data file not found."
    
    X = data[['water_usage']]
    y = data['production']

    # Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('poly', PolynomialFeatures(degree=2)),
        ('ridge', Ridge(alpha=0.1))
    ])
    
    pipeline.fit(X, y)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    
    # Range for smooth curve
    X_range = np.linspace(X.min().iloc[0], X.max().iloc[0], 100).reshape(-1, 1)
    y_range_pred = pipeline.predict(pd.DataFrame(X_range, columns=['water_usage']))
    
    plt.scatter(X, y, color='blue', label='Historical Data')
    plt.plot(X_range, y_range_pred, color='red', label='Trend (Ridge Regression)')
    
    predicted_val = None
    if input_water_usage is not None:
        input_df = pd.DataFrame([[float(input_water_usage)]], columns=['water_usage'])
        predicted_val = pipeline.predict(input_df)[0]
        plt.scatter(input_df, [predicted_val], color='green', s=150, zorder=5, label=f'Prediction: {predicted_val:.2f}')
    
    plt.xlabel("Water Usage")
    plt.ylabel("Production")
    plt.title("Phosphate Mining Production Forecasting")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save to string buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plot_url = base64.b64encode(buf.getvalue()).decode('utf8')
    plt.close()
    
    return plot_url, predicted_val

# --- Routes ---

@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('register'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        
        if user and user.check_password(password):
            if not user.is_approved and user.role not in ['Admin', 'ProcessUnit']:
                 flash('Your account is waiting for Admin approval.')
                 return redirect(url_for('login'))
            
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password')
            
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        role = request.form.get('role')
        phone = request.form.get('phone')
        dob = request.form.get('dob')
        address = request.form.get('address')
        
        if User.query.filter_by(email=email).first():
            flash('Email already exists')
            return redirect(url_for('register'))
            
        new_user = User(
            name=name, email=email, role=role, 
            phone=phone, dob=dob, address=address,
            is_approved=(role in ['Admin', 'ProcessUnit']) # Auto-approve certain roles
        )
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful! ' + ('Please wait for approval.' if not new_user.is_approved else 'You can login now.'))
        return redirect(url_for('login'))
        
    return render_template('register.html')

@app.route('/update_data', methods=['POST'])
@login_required
def update_data():
    if current_user.role not in ['ProcessUnit', 'Admin']:
        flash("Unauthorized access.")
        return redirect(url_for('dashboard'))

    new_water = request.form.get('new_water')
    new_prod = request.form.get('new_production')
    
    if new_water and new_prod:
        try:
            # Append to CSV
            with open("phosphate_data.csv", "a") as f:
                f.write(f"\n{new_water},{new_prod}")
            flash('System Updated with New Data. Model has been retrained.')
        except Exception as e:
            flash(f'Error updating data: {e}')
            
    return redirect(url_for('dashboard'))

@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    plot_url = None
    prediction = None
    
    if request.method == 'POST' and 'water_usage' in request.form:
        water = request.form.get('water_usage')
        try:
            plot_url, prediction = get_forecasting_plot(water)
        except Exception as e:
            flash(f"Error calculating forecast: {e}")

    return render_template('dashboard.html', plot_url=plot_url, prediction=prediction)

@app.route('/admin')
@login_required
def admin_panel():
    if current_user.role != 'Admin':
        return redirect(url_for('dashboard'))
    
    pending_users = User.query.filter_by(is_approved=False).all()
    all_users = User.query.all()
    return render_template('admin.html', pending_users=pending_users, all_users=all_users)

@app.route('/approve/<int:user_id>')
@login_required
def approve_user(user_id):
    if current_user.role != 'Admin':
        return redirect(url_for('dashboard'))
        
    user = User.query.get(user_id)
    if user:
        user.is_approved = True
        db.session.commit()
        flash(f'User {user.name} approved.')
    return redirect(url_for('admin_panel'))

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

def init_db():
    with app.app_context():
        db.create_all()
        # Create default admin if not exists
        if not User.query.filter_by(email='admin@gmail.com').first():
            admin = User(
                name='Technical Team Admin',
                email='admin@gmail.com',
                role='Admin',
                is_approved=True
            )
            admin.set_password('admin123@')
            db.session.add(admin)
            db.session.commit()
            print("Admin initialized.")

if __name__ == '__main__':
    if not os.path.exists('mining.db'):
        init_db()
    app.run(debug=True)
